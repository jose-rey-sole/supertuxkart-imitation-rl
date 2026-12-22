"""Evalua variantes de agente (checkpoint + config: guardia, umbrales...) en varias pistas y semillas, en paralelo,
con el mismo CLI `stk_agent play` que la evaluacion oficial. Una carrera no terminada cuenta como --max-seconds.

Uso: python racing/eval_variants.py --out runs/ev_x --variants "A=fusion/weights/v6_bc.pt|{}" "B=fusion/weights/v6_bc.pt|{\"brake_threshold\":0.3,\"brake_cancels_accel\":true}" --seeds 42 43 --workers 6
Cada variante: etiqueta=checkpoint|json_config (el JSON se mezcla sobre {"device":"cuda","unstuck":true}).
"""
import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable   # el mismo interprete que lanzo este script (venv o kit portatil)
TRACKS = ["hacienda", "cocoa_temple", "scotland", "candela_city", "snowtuxpeak", "sandtrack", "zengarden", "abyss"]


def one(job):
    label, agent_path, track, seed, out, max_s, ovr = job
    cfg = json.loads((ROOT / "configs/evaluation.json").read_text(encoding="utf-8-sig"))
    cfg.update(track=track, laps=1, max_seconds=max_s, seed=seed)
    cfg.update(ovr)  # p. ej. {"laps":3} o {"reverse":true} o {"kart":"random","player_slot":"random"}
    run_dir = Path(out) / f"{label}__{track}__{seed}"
    cfg_path = Path(out) / "cfg" / f"{track}_{seed}.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    t0 = time.time()
    try:
        subprocess.run([PY, "-m", "stk_agent", "play", agent_path, "--config", str(cfg_path), "--out", str(run_dir), "--action-timeout", "60"],
                       cwd=str(ROOT), capture_output=True, timeout=max_s * 4 + 120)
    except subprocess.TimeoutExpired:
        pass
    try:
        r = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
        x = r["results"][0]
        return dict(label=label, track=track, seed=seed, finished=bool(x["finished"]), time=x.get("finish_time"),
                    pos=x.get("native_position"), dist=x.get("overall_distance"), ok=True)
    except Exception:
        return dict(label=label, track=track, seed=seed, finished=False, time=None, pos=None, dist=None, ok=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--tracks", nargs="+", default=TRACKS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-seconds", type=float, default=200.0)
    ap.add_argument("--override", default="{}", help="JSON que se mezcla en la config de la carrera (laps, reverse, kart, player_slot...)")
    args = ap.parse_args()
    ovr = json.loads(args.override)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for v in args.variants:
        label, rest = v.split("=", 1)
        ckpt, cj = (rest.split("|", 1) + ["{}"])[:2]
        if cj.startswith("@"):  # config desde archivo (evita problemas de comillas en PowerShell)
            cj = (ROOT / cj[1:]).read_text(encoding="utf-8")
        agent = {"name": label, "entry": str(ROOT / "fusion/fusion_agent.py"), "class": "Agent",
                 "config": {"checkpoint": str(ROOT / ckpt), "device": "cuda", **json.loads(cj)}}   # unstuck: por defecto segun el modelo
        p = out / f"{label}.json"
        p.write_text(json.dumps(agent, indent=1), encoding="utf-8")
        for t in args.tracks:
            for s in args.seeds:
                jobs.append((label, str(p), t, s, str(out), args.max_seconds, ovr))
    # intercala variantes para que una pista lenta no sesgue el calendario
    jobs.sort(key=lambda j: (j[3], j[2], j[0]))
    print(f"{len(jobs)} carreras, {args.workers} en paralelo", flush=True)
    res = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, r in enumerate(pool.map(one, jobs)):
            res.append(r)
            if (i + 1) % 8 == 0:
                print(f"  {i + 1}/{len(jobs)}", flush=True)
    (out / "results.json").write_text(json.dumps(res), encoding="utf-8")
    labels = list(dict.fromkeys(r["label"] for r in res))
    print("\nvariante | validas | terminadas | tiempo medio (no term.= max) | puesto medio | distancia media")
    for lab in labels:
        rs = [r for r in res if r["label"] == lab and r["ok"]]
        fin = [r for r in rs if r["finished"]]
        tm = np.mean([r["time"] if r["finished"] else args.max_seconds for r in rs]) if rs else float("nan")
        pos = np.mean([r["pos"] for r in rs if r["pos"]]) if rs else float("nan")
        dist = np.mean([r["dist"] for r in rs if r["dist"] is not None]) if rs else float("nan")
        print(f"{lab:14s} | {len(rs):3d} | {len(fin):3d}/{len(rs):<3d} | {tm:6.1f} | {pos:4.2f} | {dist:6.0f}")
    print("\npor pista (tiempo medio; DNF=max):")
    print(f"{'pista':14s}" + "".join(f"{l:>14s}" for l in labels))
    for t in args.tracks:
        row = f"{t:14s}"
        for lab in labels:
            rs = [r for r in res if r["label"] == lab and r["track"] == t and r["ok"]]
            row += f"{np.mean([r['time'] if r['finished'] else args.max_seconds for r in rs]) if rs else float('nan'):10.0f} ({sum(r['finished'] for r in rs)}/{len(rs)})"[:14].rjust(14)
        print(row)


if __name__ == "__main__":
    main()
