"""Opcion A: umbral por accion para que el modelo dispare / use nitro / frene con la MISMA FRECUENCIA que el profesor.

La imitacion deja probabilidades calibradas, y con acciones raras casi nunca superan 0.5. Se toma un conjunto etiquetado
por el profesor sobre cuadros conducidos por el estudiante, se calcula la frecuencia de cada accion (kart en marcha) y se
elige como umbral el cuantil de las probabilidades del modelo que produce esa misma frecuencia. No reentrena nada.
Tambien informa la precision (que fraccion de sus activaciones cae a <= 5 cuadros de una del profesor).

Uso: python fusion/calibrate_thresholds.py --ckpt fusion/weights/v15L_bc.pt --data imitation/dataset_dagger_avoid --out logs/thr_v15L
Escribe <out>_items.json (fire, nitro) y <out>_all.json (fire, nitro, brake): configs listas para el agente.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import load_fusion  # noqa: E402

L = 8
COLS = {"brake": 2, "nitro": 3, "fire": 5}   # columna en actions.npy y en la salida de la red


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="imitation/dataset_dagger_avoid")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-frames", type=int, default=60000)
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()
    d = Path(args.data)
    frames = np.load(d / "frames.npy", mmap_mode="r")
    actions, aux, ep = np.load(d / "actions.npy"), np.load(d / "aux.npy"), np.load(d / "episode.npy")
    n = len(actions)
    first = np.zeros(n, np.int64)                 # indice del primer cuadro del episodio de cada cuadro
    starts = np.flatnonzero(np.r_[True, ep[1:] != ep[:-1]])
    first[:] = np.repeat(starts, np.diff(np.r_[starts, n]))
    moving = np.flatnonzero(aux[:, 0] >= 2.0)     # parado, la etiqueta depende de temporizadores del profesor
    if len(moving) > args.max_frames:
        moving = np.sort(np.random.default_rng(0).choice(moving, args.max_frames, replace=False))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = load_fusion(args.ckpt, dev).eval()
    probs = []
    with torch.no_grad():
        for s in range(0, len(moving), args.batch):
            idx = moving[s:s + args.batch]
            win = np.maximum(idx[:, None] - np.arange(L, -1, -1)[None], first[idx][:, None])
            w = torch.from_numpy(np.asarray(frames[win.ravel()]).reshape(len(idx), L + 1, *frames.shape[1:])).to(dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                out = net(w)["act"][:, -1]
            probs.append(torch.sigmoid(net.act_logits(out.float())).cpu().numpy())
    probs = np.concatenate(probs)
    thr, report = {}, {}
    for name, c in COLS.items():
        teach = actions[:, c] > 0.5
        rate = float(teach[moving].mean())
        t = float(np.clip(np.quantile(probs[:, c], 1.0 - rate), 0.02, 0.95)) if rate > 0 else 0.5
        near = np.convolve(teach.astype(np.float32), np.ones(11), mode="same") > 0.5   # +-5 cuadros
        fired = probs[:, c] > t
        thr[f"{name}_threshold"] = round(t, 4)
        report[name] = dict(teacher_rate=rate, model_rate_at_05=float((probs[:, c] > 0.5).mean()), threshold=t,
                            model_rate=float(fired.mean()),
                            precision=float(near[moving][fired].mean()) if fired.any() else 0.0,
                            chance_precision=float(near[moving].mean()))
        r = report[name]
        print(f"{name:6s} profesor {100 * rate:5.2f}% | modelo a 0.5: {100 * r['model_rate_at_05']:5.2f}% | umbral {t:.3f} -> "
              f"{100 * r['model_rate']:5.2f}% | precision {r['precision']:.2f} (al azar {r['chance_precision']:.2f})", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out + "_items.json").write_text(json.dumps({k: thr[k] for k in ("fire_threshold", "nitro_threshold")}), encoding="utf-8")
    Path(args.out + "_all.json").write_text(json.dumps(thr), encoding="utf-8")
    Path(args.out + "_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
