"""MarioCar-F: encoder CNN (preentrenado con SSL) + GRU causal sobre una ventana de L pasos.

Cabezas: accion actual (steer, accel, brake, nitro, drift, fire, rescue), acciones futuras
(steer/accel en t+1..t+H, supervision auxiliar) y velocidad/en-pista (auxiliar privilegiada,
solo etiqueta de entrenamiento: nunca entrada). El actor solo ve RGB.

Ventana: L+1 cuadros del dataset (separados FRAME_GAP pasos de politica). El paso l usa el par
(cuadro_l, cuadro_{l-1}) igual que DrivingNet/SSL, asi el encoder SSL se carga sin cambios.
"""
from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "imitation"))
from policy import FRAME_GAP, IN_H, IN_W, DrivingNet, downsample  # noqa: E402,F401

L = 8            # pasos de contexto (8 * 2 pasos de politica a 30 Hz = ~0.53 s)
HORIZON = 3      # acciones futuras auxiliares (t+1..t+3 cuadros del dataset)
N_ACT = 7        # steer, accel, brake, nitro, drift, fire, rescue
FEAT = 256 * 5 * 8


class _Res(nn.Module):
    """Bloque residual 3x3-3x3 (BN); el salto lleva 1x1 si cambia la forma."""
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.skip = None if (cin == cout and stride == 1) else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = self.b2(self.c2(torch.relu(self.b1(self.c1(x)))))
        return torch.relu(y + (x if self.skip is None else self.skip(x)))


ARCH_WIDTHS = {"mid": (32, 64, 128, 256), "large": (48, 96, 192, 384)}


def make_encoder(arch: str):
    """-> (modulo convolucional 6x72x128 -> C x5x8, C). 'base' es el DrivingNet original (compatible con el SSL)."""
    if arch == "base":
        return DrivingNet(N_ACT).features, 256
    w0, w1, w2, w3 = ARCH_WIDTHS[arch]
    enc = nn.Sequential(
        nn.Conv2d(6, w0, 3, 2, 1, bias=False), nn.BatchNorm2d(w0), nn.ReLU(inplace=True),   # 36x64
        _Res(w0, w1, 2), _Res(w1, w1, 1),                                                    # 18x32
        _Res(w1, w2, 2), _Res(w2, w2, 1),                                                    # 9x16
        _Res(w2, w3, 2), _Res(w3, w3, 1))                                                    # 5x8
    return enc, w3


class FusionNet(nn.Module):
    def __init__(self, hid: int = 256, horizon: int = HORIZON, arch: str = "base"):
        super().__init__()
        self.horizon, self.hid, self.arch = horizon, hid, arch
        self.features, ch = make_encoder(arch)
        self.proj = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(ch * 5 * 8, hid),
                                  nn.ReLU(inplace=True), nn.LayerNorm(hid))
        self.gru = nn.GRU(hid, hid, batch_first=True)
        self.act = nn.Sequential(nn.Dropout(0.2), nn.Linear(hid, N_ACT))
        self.future = nn.Linear(hid, 2 * horizon)
        self.aux = nn.Linear(hid, 2)
        self.geo = nn.Linear(hid, 4)   # geometria de pista (solo entrenamiento): lat/5, rumbo, curv20*4, curv40*4
        # Correccion de prior para pesos de clase (BC): logit_real = logit - log(pos_weight).
        self.register_buffer("logit_bias", torch.zeros(N_ACT))
        self.log_std = nn.Parameter(torch.full((1,), -1.5))  # solo lo usa PPO

    def forward(self, w: torch.Tensor) -> dict:
        """w: uint8 [B, T+1, H, W, 3] (mas antiguo primero) -> dict con tensores [B, T, *]."""
        b, t1 = w.shape[:2]
        t = t1 - 1
        x = torch.cat([w[:, 1:], w[:, :-1]], dim=-1).reshape(b * t, IN_H, IN_W, 6).permute(0, 3, 1, 2).float()
        x = x / 127.5 - 1.0
        h, _ = self.gru(self.proj(self.features(x)).reshape(b, t, -1))
        return {"act": self.act(h), "future": self.future(h), "aux": self.aux(h), "geo": self.geo(h)}

    accel_continuous = False
    obs_shape = (L + 1, IN_H, IN_W, 3)

    def new_history(self):
        return History()

    def downsample(self, rgb):
        return downsample(rgb)

    def checkpoint(self, epoch: int = 0) -> dict:
        return {"model": self.state_dict(), "epoch": epoch, "horizon": self.horizon, "L": L, "arch": self.arch, "hid": self.hid}

    def act_logits(self, out_act: torch.Tensor) -> torch.Tensor:
        """Logits de salida con prior corregido (columna 0 = steer pre-tanh, sin cambio)."""
        return out_act + self.logit_bias


class History:
    """Historial de cuadros reducidos -> ventana [L+1,H,W,3] con el mismo espaciado que el dataset."""
    def __init__(self, n: int = L):
        self.n = n
        self.buf: deque[np.ndarray] = deque(maxlen=FRAME_GAP * n + 1)

    def reset(self):
        self.buf.clear()

    def add(self, small: np.ndarray):
        self.buf.append(small)

    def window(self) -> np.ndarray:
        last = len(self.buf) - 1
        idx = [max(0, last - FRAME_GAP * j) for j in range(self.n, -1, -1)]  # antiguo -> reciente
        return np.stack([self.buf[i] for i in idx])


def load_compatible(net, state):
    """Carga un state_dict permitiendo que falte la cabeza 'geo' (checkpoints anteriores a las etiquetas de geometria)."""
    res = net.load_state_dict(state, strict=False)
    bad = [k for k in list(res.missing_keys) + list(res.unexpected_keys) if not k.startswith("geo.")]
    if bad:
        raise RuntimeError(f"checkpoint incompatible: {bad[:4]}")
    return net


def load_fusion(path, device) -> FusionNet:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if "lag" in ckpt or ckpt.get("arch") == "actionnet":   # ActionNet (N2 del equipo), misma interfaz
        from actionnet import load_actionnet
        return load_actionnet(ckpt, device)
    hid = int(ckpt.get("hid", ckpt["model"]["proj.2.weight"].shape[0]))
    net = FusionNet(hid=hid, horizon=int(ckpt.get("horizon", HORIZON)), arch=ckpt.get("arch", "base")).to(device)
    load_compatible(net, ckpt["model"])
    net.gru.flatten_parameters()
    return net
