"""Recolecta demostraciones del profesor privilegiado (con ruido DART y empujones) en el formato de build_dataset.

El estudiante solo ve RGB; el profesor usa el estado completo del simulador solo para decidir la accion.
La etiqueta guardada es SIEMPRE la accion limpia del profesor; la que se ejecuta lleva ruido/empujones para
visitar estados fuera de la linea (de ahi salen los ejemplos de recuperacion).

Uso:  python racing/collect_teacher.py --out imitation/dataset_teacher --episodes 8 --workers 3
      python racing/collect_teacher.py --out imitation/dataset_teacher_smoke --tracks lighthouse --episodes 1 --workers 1
Salida: carpeta con frames.npy / actions.npy / weights.npy / aux.npy / episode.npy / meta.json (igual que build_dataset).
"""
import argparse
import json
import shutil
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "imitation"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

TRAIN_TRACKS = ["abyss", "black_forest", "candela_city", "cornfield_crossing", "fortmagma", "gran_paradiso_island",
                "lighthouse", "minigolf", "olivermath", "ravenbridge_mansion", "sandtrack", "snowmountain",
                "snowtuxpeak", "stk_enterprise", "volcano_island", "xr591", "zengarden"]  # sin test ni mines
NOISE_LEVELS = [0.0, 0.15, 0.3]  # desviacion del ruido gaussiano sobre el steer ejecutado, por episodio
ONE_LAP = {"volcano_island"}      # su "vuelta" ya mide >4 km
ACTION_KEYS = ["steer", "acceleration", "brake", "nitro", "drift", "fire", "rescue"]


def run_episode(env, job, parts_dir, cfg, student=None):
    """Un episodio del profesor -> estadisticas; si es valido escribe su parte .npz."""
    from policy import FRAME_GAP, downsample
    from raceline import Track, compute_raceline
    from stk_agent.dataset import DRIVING_PHASES
    from teacher import NOOP, Teacher, TeacherParams
    ep_id, track, noise, seed = job
    t0 = time.time()
    laps = 1 if track in ONE_LAP else cfg["laps"]
    try:
        rgb, info = env.reset(seed=seed, options={"track": track, "laps": laps})
    except Exception as e:
        return dict(ep=ep_id, track=track, ok=False, why=f"reset: {e}")
    rng = np.random.default_rng(seed)
    tr = Track.from_arrays(env.track)
    teacher = Teacher(compute_raceline(tr), TeacherParams(**{"v_scale": cfg["v_scale"], **cfg.get("tparams", {})}), rng=rng)
    state, guard = info["privileged"], 0
    while state["phase"] not in DRIVING_PHASES and guard < 2000:
        rgb, _, _, _, info = env.step(NOOP)
        state, guard = info["privileged"], guard + 1
    frames, acts, wts, aux, geo = [], [], [], [], []
    kick_left, kick_dir, n = 0, 0.0, 0
    if student is not None:
        student.reset()
    while True:
        kart = next(k for k in state["karts"] if k["id"] == 0)
        clean, lab = teacher.act(state)
        if n % FRAME_GAP == 0:
            frames.append(downsample(rgb))
            acts.append([float(clean[key]) for key in ACTION_KEYS])
            stall = min(1.0, max(0.0, 1.0 - kart["speed"] / 3.0))  # tope 1: con v<0 crecia sin limite (pesos ~2000)
            off = 0.0 if kart["is_on_road"] else 1.0
            skill = ((1.0 + cfg.get("avoid_boost", 0.0) * float(teacher.avoiding)) * (1.0 + cfg.get("fire_boost", 0.0) * float(clean["fire"]))
                     * (1.0 + cfg.get("nitro_boost", 0.0) * float(clean["nitro"])))
            wts.append((1.0 + (cfg["stall_penalty"] - 1.0) * stall) * (1.0 + cfg.get("offroad_boost", 0.0) * off) * skill * cfg["weight"])
            aux.append([kart["speed"], float(bool(kart["is_on_road"]))])
            geo.append([float(np.clip(lab["lat"] / 5.0, -3, 3)), float(lab["head_err"]), 4.0 * lab["kappa"][1], 4.0 * lab["kappa"][2]])
        run = dict(clean)
        if student is not None:  # DAgger: el estudiante ve solo RGB; se ejecuta su accion salvo con prob. beta (profesor)
            sa = student.act(rgb).as_dict()
            if rng.random() >= cfg["beta"]:
                run = sa
        if noise > 0:
            run["steer"] = float(np.clip(clean["steer"] + rng.normal(0, noise), -1, 1))
            if kick_left == 0 and kart["speed"] > 8.0 and rng.random() < 1.0 / 450:
                kick_left, kick_dir = int(rng.integers(8, 25)), float(rng.choice([-1.0, 1.0]))
            if kick_left > 0:
                kick_left -= 1
                run["steer"] = kick_dir
        rgb, _, term, trunc, info = env.step(run)
        state = info["privileged"]
        n += 1
        if term or trunc:
            break
    kart = next(k for k in state["karts"] if k["id"] == 0)
    done = bool(kart["has_finished_race"])
    prog = float(kart["overall_distance"]) / max(float(tr.length) * laps, 1.0)
    ok = (done or (student is not None and cfg["keep_unfinished"])) and len(frames) > 100
    st = dict(ep=ep_id, track=track, noise=noise, ok=ok, finished=done, pos=int(kart["position"]), time=kart["finish_time"] if done else None,
              progress=round(prog, 2), frames=len(frames), rescues=teacher.rescues, wall=round(time.time() - t0))
    if ok:
        np.savez(Path(parts_dir) / f"{ep_id:05d}.npz", frames=np.stack(frames), actions=np.array(acts, np.float32),
                 weights=np.array(wts, np.float32), aux=np.array(aux, np.float32), geo=np.array(geo, np.float32))
    print(f"[{ep_id:4d}] {track:22s} ruido={noise:.2f} {'OK ' if ok else 'DESCARTADO'} pos={st['pos']} t={st['time']} "
          f"cuadros={len(frames)} rescates={teacher.rescues} ({st['wall']}s)", flush=True)
    return st


def run_batch(args):
    """Worker: un simulador, varios episodios. Escribe una parte .npz por episodio y devuelve sus estadisticas."""
    jobs, parts_dir, cfg = args
    from stk_agent.config import RaceSettings
    from stk_agent.env import TrainingEnv

    settings = RaceSettings.load(cfg["config"]).updated(max_seconds=cfg["max_seconds"])
    env = TrainingEnv(settings, None, True)
    student = None
    if cfg.get("student"):
        sys.path.insert(0, str(ROOT / "fusion"))
        from fusion_agent import Agent
        student = Agent({"checkpoint": cfg["student"], "device": "cuda", "unstuck": False, **cfg.get("student_config", {})})
    stats = []
    for job in jobs:
        try:
            stats.append(run_episode(env, job, parts_dir, cfg, student))
        except Exception as e:  # el motor se cae a veces: se registra, se reinicia el simulador y se sigue
            print(f"[{job[0]:4d}] {job[1]:22s} ERROR {type(e).__name__}: {e}; reiniciando simulador", flush=True)
            stats.append(dict(ep=job[0], track=job[1], ok=False, why=str(e)))
            try:
                env.close()
            except Exception:
                pass
            env = TrainingEnv(settings, None, True)
    env.close()
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="imitation/dataset_teacher")
    ap.add_argument("--config", default="configs/evaluation.json")
    ap.add_argument("--tracks", nargs="+", default=TRAIN_TRACKS)
    ap.add_argument("--episodes", type=int, default=8, help="episodios por pista (los niveles de ruido se reparten en ciclo)")
    ap.add_argument("--laps", type=int, default=2)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-seconds", type=float, default=300.0)
    ap.add_argument("--v-scale", type=float, default=1.4)
    ap.add_argument("--stall-penalty", type=float, default=20.0)
    ap.add_argument("--weight", type=float, default=1.0, help="multiplicador de peso de todos los cuadros del profesor")
    ap.add_argument("--offroad-boost", type=float, default=0.0, help="peso extra (x(1+b)) a los cuadros con el kart fuera de pista: estados de recuperacion del estudiante")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--avoid-boost", type=float, default=0.0, help="peso extra a cuadros en que el profesor esquiva un platano/chicle")
    ap.add_argument("--fire-boost", type=float, default=0.0, help="peso extra a cuadros en que el profesor usa un objeto")
    ap.add_argument("--nitro-boost", type=float, default=0.0, help="peso extra a cuadros en que el profesor usa nitro")
    ap.add_argument("--student-config-file", dest="student_config", default="{}", help="JSON extra para el Agent del estudiante (umbrales de freno/nitro/fire...)")
    ap.add_argument("--student", default=None, help="DAgger: checkpoint del estudiante (fusion .pt) que conduce; el profesor etiqueta")
    ap.add_argument("--beta", type=float, default=0.3, help="DAgger: prob. por paso de ejecutar la accion del profesor")
    ap.add_argument("--keep-unfinished", action="store_true", help="DAgger: conservar episodios no terminados (las etiquetas siguen siendo validas)")
    ap.add_argument("--teacher-params", default=None, help="JSON (archivo o texto) con campos de TeacherParams que sobreescriben los defaults (p. ej. el mejor de tune_teacher.py)")
    ap.add_argument("--finalize", action="store_true",
                    help="no simula: arma el dataset con las partes ya guardadas en <out>/_parts (tras una caida)")
    args = ap.parse_args()

    out = Path(args.out)
    if not args.finalize and out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} ya existe y no esta vacia; usa otra carpeta o borrala")
    parts = out / "_parts"
    parts.mkdir(parents=True, exist_ok=True)
    jobs = []
    for t_i, track in enumerate(args.tracks):
        for e in range(args.episodes):
            jobs.append((len(jobs), track, 0.0 if args.student else NOISE_LEVELS[e % len(NOISE_LEVELS)], args.seed + 97 * t_i + e))
    cfg = dict(avoid_boost=args.avoid_boost, fire_boost=args.fire_boost, nitro_boost=args.nitro_boost, config=args.config, max_seconds=args.max_seconds, laps=args.laps, v_scale=args.v_scale,
               stall_penalty=args.stall_penalty, weight=args.weight, offroad_boost=args.offroad_boost,
               tparams=(json.loads(Path(args.teacher_params).read_text(encoding="utf-8")) if args.teacher_params and Path(args.teacher_params).exists() else json.loads(args.teacher_params or "{}")),
               student=args.student, student_config=(json.loads(Path(args.student_config).read_text(encoding="utf-8")) if Path(args.student_config).exists() else json.loads(args.student_config)), beta=args.beta, keep_unfinished=args.keep_unfinished)
    shards = [jobs[w::args.workers] for w in range(args.workers)]
    stats = []
    if args.finalize:
        have = {int(q.stem) for q in parts.glob("*.npz")}
        for j in jobs:
            if j[0] in have:
                n = len(np.load(parts / f"{j[0]:05d}.npz")["actions"])
                stats.append(dict(ep=j[0], track=j[1], noise=j[2], ok=True, frames=n))
        print(f"finalize: {len(stats)} partes encontradas", flush=True)
    else:
        print(f"{len(jobs)} episodios en {args.workers} simuladores -> {out}", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for res in pool.map(run_batch, [(s, str(parts), cfg) for s in shards if s]):
                stats += res

    good = sorted([s for s in stats if s["ok"]], key=lambda s: s["ep"])
    if not good:
        raise SystemExit("Ningun episodio valido.")
    counts = [s["frames"] for s in good]
    total = int(sum(counts))
    from policy import IN_H, IN_W
    frames = np.lib.format.open_memmap(out / "frames.npy", mode="w+", dtype=np.uint8, shape=(total, IN_H, IN_W, 3))
    actions, weights, auxs, geos, o = [], [], [], [], 0
    for s in good:
        z = np.load(parts / f"{s['ep']:05d}.npz")
        n = len(z["actions"])
        frames[o:o + n] = z["frames"]
        actions.append(z["actions"]); weights.append(z["weights"]); auxs.append(z["aux"])
        geos.append(z["geo"] if "geo" in z.files else np.full((n, 4), np.nan, np.float32))
        o += n
    frames.flush()
    np.save(out / "actions.npy", np.concatenate(actions)); np.save(out / "weights.npy", np.concatenate(weights))
    np.save(out / "aux.npy", np.concatenate(auxs)); np.save(out / "geo.npy", np.concatenate(geos))
    np.save(out / "episode.npy", np.concatenate([np.full(n, i, dtype=np.int64) for i, n in enumerate(counts)]))
    (out / "meta.json").write_text(json.dumps({"tracks": [s["track"] for s in good], "frames": total, "source": "teacher",
                                               "episodes": good, "discarded": [s for s in stats if not s["ok"]]}), encoding="utf-8")
    if not args.finalize:   # con --finalize se conservan las partes (un error de argumentos borraria todo)
        shutil.rmtree(parts, ignore_errors=True)
    a = np.concatenate(actions)
    print(f"Total: {total} cuadros, {len(good)}/{len(stats)} episodios validos -> {out}")
    print("accel/brake/nitro/drift/fire/rescue rate:", a[:, 1:].mean(axis=0).round(3))
    for s in stats:
        if not s["ok"]:
            print("  descartado:", s)


if __name__ == "__main__":
    main()
