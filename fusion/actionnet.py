"""ActionNet (modelo N2 del equipo): ResNet-18 de 4 canales, reconstruido segun train_action_net.py y los pesos.

Entrada: RGB 160x90 actual (normalizado ImageNet) + canal diferencia ((actual - anterior).mean * 4, imagen de `lag`
decisiones atras). Salida 7: volante (tanh), acelerador (sigmoid, continuo), freno, nitro, derrape, objeto, rescate.
Se expone con la misma interfaz que FusionNet (forward(ventana) -> {"act": [B,1,7]}, act_logits, logit_bias, log_std,
features) para que el agente, la evaluacion y el RL lo usen sin cambios.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import torch
import torch.nn as nn

H, W = 90, 160


class _Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.downsample = None
        if stride != 1 or cin != cout:
            self.downsample = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = torch.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return torch.relu(y + (x if self.downsample is None else self.downsample(x)))


def downsample_n2(rgb: np.ndarray, mode: str = "mean") -> np.ndarray:
    """uint8 [360,640,3] -> uint8 [90,160,3]. 'mean': promedio de bloques; 'nearest': un pixel de cada bloque."""
    h, w, _ = rgb.shape
    if h % H == 0 and w % W == 0:
        fh, fw = h // H, w // W
        if mode == "nearest":
            return rgb[fh // 2::fh, fw // 2::fw].copy()
        return rgb.reshape(H, fh, W, fw, 3).mean(axis=(1, 3)).astype(np.uint8)
    t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None].float()
    return torch.nn.functional.interpolate(t, size=(H, W), mode="area")[0].permute(1, 2, 0).numpy().astype(np.uint8)


class LagHistory:
    """Ventana [2,H,W,3] = (cuadro de `lag` decisiones atras, cuadro actual)."""
    def __init__(self, lag: int):
        self.lag = lag
        self.buf: deque = deque(maxlen=lag + 1)

    def reset(self):
        self.buf.clear()

    def add(self, small):
        self.buf.append(small)

    def window(self):
        return np.stack([self.buf[0], self.buf[-1]])


class RescueRule:
    """Regla del agente original: rescate si p > `th` durante `k` decisiones seguidas, solo despues de haberse movido
    (`moved_min` cuadros con movimiento) y con una espera de `cooldown` decisiones entre solicitudes."""
    def __init__(self, th: float = 0.7, k: int = 3, moved_min: int = 20, cooldown: int = 60):
        self.th, self.k, self.moved_min, self.cooldown = th, k, moved_min, cooldown
        self.reset()

    def reset(self):
        self.run, self.moved, self.wait = 0, 0, 0

    def update(self, p: float, window) -> bool:
        motion = np.abs(window[1][::4, ::4].astype(np.int16) - window[0][::4, ::4].astype(np.int16)).mean() / 255.0
        self.moved += int(motion > 0.01)
        self.wait = max(self.wait - 1, 0)
        self.run = self.run + 1 if p > self.th else 0
        if self.run >= self.k and self.moved > self.moved_min and self.wait == 0:
            self.run, self.wait = 0, self.cooldown
            return True
        return False


class ActionNet(nn.Module):
    arch = "actionnet"
    accel_continuous = True
    obs_shape = (2, H, W, 3)

    def __init__(self, lag: int = 5, resize: str = "mean"):
        super().__init__()
        self.lag, self.resize = lag, resize
        self.stem = nn.Sequential(nn.Conv2d(4, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
                                  nn.MaxPool2d(3, 2, 1))
        widths = (64, 64, 128, 256, 512)
        for i in range(1, 5):
            cin, cout = widths[i - 1], widths[i]
            setattr(self, f"l{i}", nn.Sequential(_Block(cin, cout, 1 if i == 1 else 2), _Block(cout, cout, 1)))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 7))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.register_buffer("logit_bias", torch.zeros(7))
        self.log_std = nn.Parameter(torch.full((1,), -1.5))   # solo lo usa el RL

    @property
    def features(self) -> nn.ModuleList:
        return nn.ModuleList([self.stem, self.l1, self.l2, self.l3, self.l4])

    def new_history(self) -> LagHistory:
        return LagHistory(self.lag)

    def downsample(self, rgb):
        return downsample_n2(rgb, self.resize)

    def forward(self, w: torch.Tensor) -> dict:
        """w: uint8 [B,2,H,W,3] (anterior, actual) -> {"act": [B,1,7]}."""
        prev = w[:, 0].permute(0, 3, 1, 2).float() / 255
        cur = w[:, 1].permute(0, 3, 1, 2).float() / 255
        diff = (cur - prev).mean(1, keepdim=True) * 4
        x = torch.cat(((cur - self.mean) / self.std, diff), 1)
        h = self.pool(self.l4(self.l3(self.l2(self.l1(self.stem(x)))))).flatten(1)
        return {"act": self.head(h)[:, None]}

    def act_logits(self, out_act: torch.Tensor) -> torch.Tensor:
        return out_act + self.logit_bias

    def checkpoint(self, epoch: int = 0) -> dict:
        return {"model": self.state_dict(), "lag": self.lag, "arch": self.arch, "resize": self.resize, "epoch": epoch}


def load_actionnet(ck: dict, device) -> ActionNet:
    net = ActionNet(lag=int(ck.get("lag", 5)), resize=ck.get("resize", "mean")).to(device)
    res = net.load_state_dict(ck["model"], strict=False)
    bad = [k for k in list(res.missing_keys) + list(res.unexpected_keys) if k not in ("logit_bias", "log_std")]
    if bad:
        raise RuntimeError(f"checkpoint ActionNet incompatible: {bad[:5]}")
    return net
