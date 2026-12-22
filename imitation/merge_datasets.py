"""Une varios datasets en carpeta (formato build_dataset) en uno solo, en el orden dado.

Uso: python imitation/merge_datasets.py --inputs imitation/dataset_teacher imitation/dataset_v2 --out imitation/dataset_v3
(train_bc --val-last reserva los ULTIMOS episodios: poner al final el dataset con el que se quiere validar.)
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} ya existe y no esta vacia")
    out.mkdir(parents=True, exist_ok=True)
    srcs = [Path(p) for p in args.inputs]
    metas = [json.loads((s / "meta.json").read_text(encoding="utf-8")) for s in srcs]
    sizes = [np.load(s / "frames.npy", mmap_mode="r").shape[0] for s in srcs]
    total = int(sum(sizes))
    shape = np.load(srcs[0] / "frames.npy", mmap_mode="r").shape[1:]
    frames = np.lib.format.open_memmap(out / "frames.npy", mode="w+", dtype=np.uint8, shape=(total,) + shape)
    o, ep_off, eps = 0, 0, []
    for s, n in zip(srcs, sizes):
        src = np.load(s / "frames.npy", mmap_mode="r")
        for a in range(0, n, 20000):
            frames[o + a:o + min(a + 20000, n)] = src[a:a + 20000]
        e = np.load(s / "episode.npy")
        eps.append(e + ep_off)
        ep_off += int(e.max()) + 1
        o += n
        print(f"  {s}: {n} cuadros", flush=True)
    frames.flush()
    for k in ("actions", "weights", "aux"):
        np.save(out / f"{k}.npy", np.concatenate([np.load(s / f"{k}.npy") for s in srcs]))
    geos = [np.load(s / "geo.npy") if (s / "geo.npy").exists() else np.full((n, 4), np.nan, np.float32) for s, n in zip(srcs, sizes)]
    np.save(out / "geo.npy", np.concatenate(geos))
    np.save(out / "episode.npy", np.concatenate(eps))
    (out / "meta.json").write_text(json.dumps({"tracks": [t for m in metas for t in m["tracks"]], "frames": total,
                                               "merged_from": [str(s) for s in srcs]}), encoding="utf-8")
    print(f"Total: {total} cuadros, {ep_off} episodios -> {out}")


if __name__ == "__main__":
    main()
