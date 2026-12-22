"""Detector de atasco por imagen + maniobra de recuperacion (reversa y, si no basta, rescue).

El agente solo ve RGB, asi que 'estancado' se mide como ausencia de movimiento en la
escena: diferencia media entre cuadros dentro de una ventana. Se usa solo el centro del
cuadro para ignorar el HUD (cronometro, minimapa). El umbral se calibra con
imitation/calibrate_stall.py contra la velocidad real de los episodios.
"""
from __future__ import annotations

from collections import deque

import numpy as np

# Recorte del cuadro 72x128 sin HUD (filas, columnas)
CROP = (slice(12, 56), slice(16, 112))


def _gray(small_rgb: np.ndarray) -> np.ndarray:
    return small_rgb[CROP].astype(np.float32).mean(axis=2)


class UnstuckGuard:
    """update(small_rgb) -> None | dict con los controles de recuperacion para este paso."""

    def __init__(self, window: int = 45, thresh: float = 1.5, reverse_steps: int = 36,
                 forward_steps: int = 20, max_reverse_tries: int = 2, grace: int = 60,
                 speed_thresh: float = 0.0, speed_window: int = 30, rescue_cooldown: int = 150):
        # speed_thresh > 0 activa el detector por VELOCIDAD PREDICHA desde la imagen (cabeza auxiliar del modelo): atasco si
        # |v_pred| < speed_thresh durante speed_window pasos. Detecta atascos con fondo en movimiento (agua, molinos) que la
        # diferencia entre cuadros no ve.
        self.speed_thresh, self.speed_window = speed_thresh, speed_window
        self.rescue_cooldown = rescue_cooldown   # tras un rescate el kart queda quieto unos segundos: no volver a disparar
        self.window, self.thresh = window, thresh
        self.reverse_steps, self.forward_steps = reverse_steps, forward_steps
        self.max_reverse_tries, self.grace = max_reverse_tries, grace
        self.reset()

    def reset(self):
        self.hist: deque[np.ndarray] = deque(maxlen=self.window)
        self.sp: deque[float] = deque(maxlen=self.speed_window)
        self.phase, self.left, self.tries, self.steer_dir, self.age = None, 0, 0, 1.0, 0
        self.cooldown = 0

    def motion(self) -> float:
        if len(self.hist) < self.window:
            return float("inf")
        last = self.hist[-1]
        return max(float(np.abs(f - last).mean()) for f in list(self.hist)[:-1])

    def update(self, small_rgb: np.ndarray, pred_speed: float | None = None):
        self.age += 1
        self.hist.append(_gray(small_rgb))
        if pred_speed is not None:
            self.sp.append(abs(float(pred_speed)))
        if self.cooldown > 0 and self.phase is None:
            self.cooldown -= 1
            self.sp.clear()
            return None
        if self.phase == "reverse":
            self.left -= 1
            if self.left <= 0:
                self.phase, self.left = "forward", self.forward_steps
            return {"steer": -self.steer_dir, "acceleration": 0.0, "brake": True, "rescue": False}
        if self.phase == "forward":
            self.left -= 1
            if self.left <= 0:
                self.phase = None
                self.hist.clear()  # exige otra ventana completa antes de volver a disparar
                self.sp.clear()
            return {"steer": self.steer_dir, "acceleration": 1.0, "brake": False, "rescue": False}
        motion = self.motion()
        moving_img = motion >= self.thresh
        stuck_sp = (self.speed_thresh > 0 and len(self.sp) == self.speed_window and max(self.sp) < self.speed_thresh)
        if self.age < self.grace or (moving_img and not stuck_sp):
            # Los intentos solo se olvidan si se OBSERVO movimiento: con la ventana a medio llenar (justo despues de una
            # maniobra) motion() es infinito y antes borraba la cuenta, por lo que nunca se llegaba al rescate.
            speed_pending = self.speed_thresh > 0 and 0 < len(self.sp) < self.speed_window
            if moving_img and np.isfinite(motion) and not stuck_sp and not speed_pending:
                self.tries = 0
            return None
        # Atascado (por imagen quieta o por velocidad predicha ~0).
        self.steer_dir = -self.steer_dir
        self.hist.clear()
        self.sp.clear()
        if self.tries >= self.max_reverse_tries:
            self.tries = 0
            self.cooldown = self.rescue_cooldown
            return {"steer": 0.0, "acceleration": 0.0, "brake": False, "rescue": True}
        self.tries += 1
        self.phase, self.left = "reverse", self.reverse_steps
        return {"steer": -self.steer_dir, "acceleration": 0.0, "brake": True, "rescue": False}
