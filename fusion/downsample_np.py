"""Reduccion de imagen de N2 SOLO con numpy, para que los simuladores no tengan que cargar PyTorch (ahorra ~0.6 GB cada
uno). Debe dar exactamente lo mismo que actionnet.downsample_n2 para los tamanos multiplos de 160x90."""
import numpy as np

H, W = 90, 160


def downsample_n2(rgb: np.ndarray, mode: str = "mean") -> np.ndarray:
    h, w, _ = rgb.shape
    if h % H or w % W:
        raise ValueError(f"resolucion no multiplo de {W}x{H}: {w}x{h}")
    fh, fw = h // H, w // W
    if mode == "nearest":
        return rgb[fh // 2::fh, fw // 2::fw].copy()
    return rgb.reshape(H, fh, W, fw, 3).mean(axis=(1, 3)).astype(np.uint8)
