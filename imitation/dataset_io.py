"""Carga de datasets de imitacion: .npz pequeno (en RAM) o carpeta con .npy (cuadros en memmap, no caben en la GPU).

Formato carpeta (build_dataset.py --out <carpeta>): frames.npy [N,72,128,3] uint8 (memmap), actions.npy, weights.npy,
aux.npy, episode.npy y meta.json (pista de cada episodio). Los cuadros se leen por lote con fetch().
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


def load_dataset(paths) -> dict:
    """paths: una carpeta, o uno/varios .npz (se concatenan, ids de episodio desplazados)."""
    paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
    if len(paths) == 1 and Path(paths[0]).is_dir():
        p = Path(paths[0])
        d = {k: np.load(p / f"{k}.npy", mmap_mode="r" if k == "frames" else None)
             for k in ("frames", "actions", "weights", "aux", "episode")}
        d["tracks"] = json.loads((p / "meta.json").read_text(encoding="utf-8"))["tracks"]
        d["geo"] = np.load(p / "geo.npy") if (p / "geo.npy").exists() else np.full((len(d["actions"]), 4), np.nan, np.float32)
        return d
    parts = [np.load(q) for q in paths]
    offsets = np.cumsum([0] + [int(q["episode"].max()) + 1 for q in parts[:-1]])
    out = {"frames": np.concatenate([q["frames"] for q in parts]),
           "actions": np.concatenate([q["actions"] for q in parts]),
           "episode": np.concatenate([q["episode"] + o for q, o in zip(parts, offsets)]),
           "weights": np.concatenate([q["weights"] if "weights" in q.files else np.ones(len(q["frames"]), np.float32) for q in parts])}
    if all("aux" in q.files for q in parts):
        out["aux"] = np.concatenate([q["aux"] for q in parts])
    out["tracks"] = [t for q in parts for t in q["tracks"].tolist()]
    return out


def fetch(frames: np.ndarray, idx: torch.Tensor, dev) -> torch.Tensor:
    """idx: tensor de indices (cualquier forma, cualquier dispositivo) -> uint8 [*idx.shape, H, W, 3] en dev.
    Lee en orden creciente (mas rapido sobre memmap) y restaura el orden pedido."""
    ix = idx.detach().cpu().numpy()
    flat = ix.reshape(-1)
    order = np.argsort(flat, kind="stable")
    out = np.empty((flat.size,) + frames.shape[1:], np.uint8)
    out[order] = frames[flat[order]]
    t = torch.from_numpy(out)
    if dev.type == "cuda":
        t = t.pin_memory().to(dev, non_blocking=True)
    return t.reshape(*ix.shape, *frames.shape[1:])
