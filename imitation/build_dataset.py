"""Convierte episodios humanos en un dataset de entrenamiento.

Uso con manifiesto (recomendado; lo escribe tools/ingest_zips.py y es la unica fuente de que episodios entran):
    python imitation/build_dataset.py --manifest data/MANIFEST_dataset.csv --out imitation/dataset_v2 --workers 12
Uso clasico:
    python imitation/build_dataset.py --root data/local --out imitation/dataset.npz --workers 8 --exclude-tracks hacienda

--out terminado en .npz -> un solo archivo comprimido en RAM (datasets chicos). Cualquier otra cosa -> carpeta con .npy
(cuadros en memmap), necesaria cuando los cuadros no caben en la GPU.
"""
import argparse
import csv
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from policy import FRAME_GAP, IN_H, IN_W, downsample  # noqa: E402
from stk_agent.dataset import DRIVING_PHASES, Episode, discover_episodes  # noqa: E402


def process_episode(job):
    """Un episodio -> (frames, actions, weights, aux) o None. Independiente, para correr en paralelo."""
    path, track, ep_weight, stall_speed, stall_penalty = job
    ep = Episode(path)
    if ep.meta.get("source") != "human":
        return None
    human_slot = ep.meta["human_slot"]
    frames, actions, weights, aux = [], [], [], []
    # Un solo estado privilegiado por cuadro GUARDADO (no por cada transicion del video,
    # y no dos veces): iter_transitions sin privileged=True evita decodificar JSON de mas.
    with h5py.File(ep.path / "data.h5", "r") as hf:
        for i, s in enumerate(ep.iter_transitions(phases=DRIVING_PHASES)):
            if i % FRAME_GAP:
                continue
            frames.append(downsample(s["observation"]))
            actions.append(s["action"][:7].astype(np.float32))  # steer, accel, brake, nitro, drift, fire, rescue
            state = Episode._state(hf, s["frame_id"])
            kart = next(k for k in state["karts"] if k["id"] == human_slot)
            # Cuadro casi detenido (atascado contra algo) -> penalizacion maxima; a velocidad
            # normal, peso 1. Asi el modelo aprende con mucho mas cuidado justo las correcciones
            # que el humano hizo para salir de un atasco, en vez de que se diluyan entre el resto.
            stall = min(1.0, max(0.0, 1.0 - kart["speed"]/stall_speed))  # tope 1: con v<0 crecia sin limite (pesos ~2000)
            weights.append((1.0 + (stall_penalty - 1.0)*stall) * ep_weight)
            # Etiquetas auxiliares privilegiadas (solo para entrenar cabezas auxiliares, nunca como entrada).
            aux.append([kart["speed"], float(bool(kart["is_on_road"]))])
    if not frames:
        return None
    return np.stack(frames), np.stack(actions), np.array(weights, dtype=np.float32), np.array(aux, dtype=np.float32)


def run_job(args):
    """Worker: procesa y, si hay carpeta de partes, escribe el resultado a disco (evita mover GBs entre procesos)."""
    job, part_file = args
    res = process_episode(job)
    if res is None:
        return None
    if part_file is None:
        return res
    f, a, w, ax = res
    np.savez(part_file, frames=f, actions=a, weights=w, aux=ax)
    return len(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=None, help="CSV de tools/ingest_zips.py: entran los episodios con decision 'elegido'")
    ap.add_argument("--root", default="data/local")
    ap.add_argument("--out", default="imitation/dataset.npz")
    ap.add_argument("--stall-speed", type=float, default=3.0,
                     help="m/s por debajo de esto se considera 'estancado' (cuadros con el kart casi detenido)")
    ap.add_argument("--stall-penalty", type=float, default=20.0,
                     help="peso maximo en la perdida para los cuadros mas estancados")
    ap.add_argument("--exclude-tracks", nargs="*", default=[],
                     help="pistas reservadas para test (solo modo --root; con manifiesto ya vienen excluidas)")
    ap.add_argument("--recovery-weight", type=float, default=1.0,
                     help="multiplicador de peso para todos los cuadros (usar >1 con episodios de recuperacion)")
    ap.add_argument("--workers", type=int, default=1, help="procesos en paralelo (uno por episodio)")
    ap.add_argument("--max-episodes", type=int, default=0, help="0 = todos; util para pruebas rapidas")
    args = ap.parse_args()

    if args.manifest:
        with open(args.manifest, encoding="utf-8") as f:
            sel = [r for r in csv.DictReader(f) if r["decision"] == "elegido" and r["dest"] and Path(r["dest"]).exists()]
        items = [(Path(r["dest"]), r["track"]) for r in sel]
        print(f"manifiesto: {len(items)} episodios elegidos con carpeta existente")
    else:
        items = []
        for p in discover_episodes(args.root):
            t = Episode(p).settings["track"]
            if t not in args.exclude_tracks:
                items.append((p, t))
    if args.max_episodes:
        items = items[:args.max_episodes]

    as_dir = not str(args.out).endswith(".npz")
    out = Path(args.out)
    parts_dir = out / "_parts"
    if as_dir:
        if out.exists() and any(out.iterdir()):
            raise SystemExit(f"{out} ya existe y no esta vacia; usa otra carpeta o borrala")
        parts_dir.mkdir(parents=True, exist_ok=True)
    jobs = [((p, t, args.recovery_weight, args.stall_speed, args.stall_penalty), parts_dir / f"{i:05d}.npz" if as_dir else None)
            for i, (p, t) in enumerate(items)]

    tracks, counts, results = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for (job, part), res in zip(jobs, pool.map(run_job, jobs)):  # map conserva el orden de los episodios
            if res is None:
                print(f"  (sin cuadros de conduccion: {job[0].name})", flush=True)
                continue
            n = res if as_dir else len(res[0])
            tracks.append(job[1])
            counts.append(n)
            results.append(part if as_dir else res)
            print(f"{job[0].name[:10]} track={job[1]} frames={n}", flush=True)

    total = int(sum(counts))
    ep_ids = np.concatenate([np.full(n, i, dtype=np.int64) for i, n in enumerate(counts)])
    if as_dir:
        frames = np.lib.format.open_memmap(out / "frames.npy", mode="w+", dtype=np.uint8, shape=(total, IN_H, IN_W, 3))
        actions, weights, auxs, o = [], [], [], 0
        for part in results:
            z = np.load(part)
            n = len(z["actions"])
            frames[o:o + n] = z["frames"]
            actions.append(z["actions"]); weights.append(z["weights"]); auxs.append(z["aux"])
            o += n
        frames.flush()
        actions, weights, auxs = np.concatenate(actions), np.concatenate(weights), np.concatenate(auxs)
        np.save(out / "actions.npy", actions); np.save(out / "weights.npy", weights)
        np.save(out / "aux.npy", auxs); np.save(out / "episode.npy", ep_ids)
        (out / "meta.json").write_text(json.dumps({"tracks": tracks, "frames": total}), encoding="utf-8")
        shutil.rmtree(parts_dir, ignore_errors=True)
    else:
        actions = np.concatenate([r[1] for r in results]); weights = np.concatenate([r[2] for r in results])
        np.savez_compressed(out, frames=np.concatenate([r[0] for r in results]), actions=actions, episode=ep_ids,
                            tracks=np.array(tracks), weights=weights, aux=np.concatenate([r[3] for r in results]))
    print(f"Total: {total} frames, {len(counts)} episodios -> {out}")
    from collections import Counter
    print("episodios por pista:", dict(Counter(tracks).most_common()))
    print("steer mean/std:", actions[:, 0].mean().round(3), actions[:, 0].std().round(3))
    print("accel/brake/nitro/drift/fire/rescue rate:", actions[:, 1:].mean(axis=0).round(3))
    stalled_frac = (weights > 1.0).mean()
    print(f"cuadros estancados (peso>1): {stalled_frac*100:.1f}%  peso promedio: {weights.mean():.2f}")


if __name__ == "__main__":
    main()
