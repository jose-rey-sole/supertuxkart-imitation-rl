"""Politica por imitacion: CNN sobre 2 frames RGB (actual + 2 pasos atras) -> acciones.

Este archivo es el `entry` del agente (agent.json) y tambien lo importan los
scripts de entrenamiento, asi que solo depende de numpy y torch.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

IN_H, IN_W = 72, 128
FRAME_GAP = 2  # pasos de politica entre el frame actual y el previo (igual que build_dataset --stride)
OUT_DIM = 7    # steer, acceleration, brake, nitro, drift, fire, rescue (checkpoints viejos: 6)


def downsample(rgb: np.ndarray) -> np.ndarray:
    """uint8 [H,W,3] -> uint8 [IN_H,IN_W,3] promediando bloques (identico en train y en el agente)."""
    h, w, _ = rgb.shape
    if h % IN_H == 0 and w % IN_W == 0:
        fh, fw = h // IN_H, w // IN_W
        small = rgb.reshape(IN_H, fh, IN_W, fw, 3).mean(axis=(1, 3))
    else:
        t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None].float()
        small = nn.functional.interpolate(t, size=(IN_H, IN_W), mode="area")[0].permute(1, 2, 0).numpy()
    return np.clip(np.rint(small), 0, 255).astype(np.uint8)


def _block(cin, cout, stride):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class DrivingNet(nn.Module):
    def __init__(self, out_dim: int = OUT_DIM):
        super().__init__()
        self.features = nn.Sequential(
            _block(6, 32, 2), _block(32, 32, 1),
            _block(32, 64, 2), _block(64, 64, 1),
            _block(64, 128, 2), _block(128, 128, 1),
            _block(128, 256, 2),
        )  # 72x128 -> 5x8
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(256 * 5 * 8, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.2), nn.Linear(256, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,6,H,W] float en [-1,1]. Devuelve logits/valores crudos [B,OUT_DIM].
        return self.head(self.features(x))


def to_input(cur: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
    """cur/prev: uint8 [B,H,W,3] -> float [B,6,H,W] en [-1,1]."""
    x = torch.cat([cur, prev], dim=-1).permute(0, 3, 1, 2).float()
    return x / 127.5 - 1.0


class Agent:
    def __init__(self, config: dict):
        self.config = config
        device = config.get("device", "cpu")
        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)
        ckpt = torch.load(config["checkpoint"], map_location=self.device, weights_only=False)
        self.out_dim = int(ckpt.get("out_dim", 6))  # checkpoints previos a 'rescue' tienen 6 salidas
        self.model = DrivingNet(self.out_dim).to(self.device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()
        self.accel_threshold = float(config.get("accel_threshold", 0.4))
        self.frames: list[np.ndarray] = []
        # Guardia anti-atasco por imagen (ver unstuck.py). El umbral 4.0 queda muy por debajo del
        # p1 de movimiento en conduccion humana (8.95), asi que solo dispara con vista casi congelada.
        self.guard = None
        if config.get("unstuck", True):
            from unstuck import UnstuckGuard
            self.guard = UnstuckGuard(thresh=float(config.get("unstuck_thresh", 4.0)))
        self.recoveries = 0

    def reset(self):
        self.frames = []
        if self.guard is not None:
            self.guard.reset()

    @torch.no_grad()
    def act(self, rgb):
        from stk_agent import Action

        small = downsample(rgb)
        self.frames.append(small)
        self.frames = self.frames[-(FRAME_GAP + 1):]
        if self.guard is not None:
            override = self.guard.update(small)
            if override is not None:
                self.recoveries += 1
                return Action(nitro=False, drift=False, fire=False, **override)
        cur, prev = self.frames[-1], self.frames[0]
        x = to_input(torch.from_numpy(cur)[None].to(self.device), torch.from_numpy(prev)[None].to(self.device))
        out = self.model(x)[0].float().cpu()
        steer = float(torch.tanh(out[0]))
        p = torch.sigmoid(out[1:]).numpy()
        return Action(
            steer=max(-1.0, min(1.0, steer)),
            acceleration=1.0 if p[0] > self.accel_threshold else 0.0,
            brake=bool(p[1] > 0.5),
            nitro=bool(p[2] > 0.5),
            drift=bool(p[3] > 0.5),
            fire=bool(p[4] > 0.5),
            rescue=bool(len(p) > 5 and p[5] > 0.5),
        )

    def close(self):
        pass
