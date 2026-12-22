"""DAgger sobre N2: el modelo conduce carreras COMPLETAS (3 vueltas, 20 karts, normales y en reversa) como en competencia y
el profesor privilegiado anota en cada cuadro que habria hecho. Guarda pares (cuadro anterior, actual) 160x90 y la
etiqueta [volante, acelerar, freno, nitro, derrape, objeto, valido].
Uso: python racing/collect_n2.py --init fusion/weights/BEST_pc2_it270.pt --out imitation/dagger_n2_r1 --minutes 40"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "fusion"))


def main():
    import numpy as np
    import torch

    from actionnet import RescueRule
    from model import load_fusion
    from rl_env import worker

    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--envs", type=int, default=28)
    ap.add_argument("--minutes", type=float, default=40)
    ap.add_argument("--max-samples", type=int, default=200_000)
    ap.add_argument("--every", type=int, default=3, help="guardar un cuadro de cada N por simulador")
    ap.add_argument("--beta", type=float, default=0.1, help="probabilidad por paso de ejecutar la accion del profesor")
    ap.add_argument("--reverse-frac", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} ya existe y no esta vacia")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    dev = torch.device("cuda")
    net = load_fusion(args.init, dev).eval()
    opts = dict(obs="actionnet", resize=net.resize, teacher=True, fast_render=True, reverse_frac=args.reverse_frac,
                all_laps=True, patience=600, hard_frac=0.25,
                hard_tracks=["xr591", "cocoa_temple", "stk_enterprise", "hacienda", "black_forest", "minigolf"])
    cfg = str(ROOT / "configs/evaluation_20karts.json")
    ctx = mp.get_context("spawn")
    conns, procs = [], []
    N = args.envs
    for i in range(N):
        a, b = ctx.Pipe()
        p = ctx.Process(target=worker, args=(b, cfg, args.seed * 100_000 + 1000 * i, 600.0, 3, 300.0, opts))
        p.start(); b.close()
        conns.append(a); procs.append(p)
    hist = [net.new_history() for _ in range(N)]
    rules = [RescueRule() for _ in range(N)]
    demo = np.zeros((N, 7), np.float32)
    for i, c in enumerate(conns):
        m = c.recv(); hist[i].add(m["small"]); demo[i] = m["demo"]
    pairs = np.lib.format.open_memmap(out / "pairs.npy", mode="w+", dtype=np.uint8, shape=(args.max_samples, 2, 90, 160, 3))
    labels = np.zeros((args.max_samples, 7), np.float32)
    n, steps, eps = 0, [i % args.every for i in range(N)], []
    print(f"{N} simuladores listos; recolectando {args.minutes:.0f} min o {args.max_samples} muestras", flush=True)

    def save():
        pairs.flush()
        np.save(out / "labels.npy", labels[:n])
        (out / "meta.json").write_text(json.dumps(dict(n=n, init=args.init, episodes=len(eps),
                                                       finished=sum(e["finished"] for e in eps))), encoding="utf-8")

    @torch.no_grad()
    def act(ids):
        nonlocal n
        win = np.stack([hist[i].window() for i in ids])
        for j, i in enumerate(ids):                    # guardar el cuadro que se va a decidir, con la etiqueta del profesor
            steps[i] += 1
            if steps[i] % args.every == 0 and n < args.max_samples:
                pairs[n] = win[j]; labels[n] = demo[i]; n += 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = net(torch.from_numpy(win).to(dev))["act"][:, -1]
        o = net.act_logits(o.float())
        steer = torch.tanh(o[:, 0]).cpu().numpy()
        p = torch.sigmoid(o[:, 1:]).cpu().numpy()
        for j, i in enumerate(ids):
            if demo[i, 6] > 0 and rng.random() < args.beta:      # de vez en cuando conduce el profesor
                d = demo[i]
                a = dict(steer=float(d[0]), acceleration=float(d[1]), brake=bool(d[2]), nitro=bool(d[3]), drift=bool(d[4]),
                         fire=bool(d[5]), rescue=False)
            else:                                                 # decide como el agente de competencia
                a = dict(steer=float(steer[j]), acceleration=float(p[j, 0]), brake=bool(p[j, 1] > 0.5), nitro=bool(p[j, 2] > 0.5),
                         drift=bool(p[j, 3] > 0.5), fire=bool(p[j, 4] > 0.5), rescue=rules[i].update(float(p[j, 5]), win[j]))
            conns[i].send(("step", a))

    def collect(ids):
        for i in ids:
            m = conns[i].recv()
            if m["done"]:
                hist[i] = net.new_history(); rules[i].reset()
                if m.get("ep"):
                    eps.append(m["ep"])
            hist[i].add(m["small"]); demo[i] = m["demo"]

    groups = [list(range(N // 2)), list(range(N // 2, N))]
    t0, last = time.time(), time.time()
    for g in groups:
        act(g)
    while time.time() - t0 < args.minutes * 60 and n < args.max_samples:
        for g in groups:
            collect(g)
            act(g)
        if time.time() - last > 300:
            last = time.time()
            save()
            fin = [e for e in eps if e["finished"]]
            print(f"{(time.time() - t0) / 60:5.1f} min | muestras {n} | carreras {len(eps)} terminadas {len(fin)} | puesto medio "
                  f"{np.mean([e['pos'] for e in eps]) if eps else float('nan'):.1f}", flush=True)
    save()
    fin = [e for e in eps if e["finished"]]
    print(f"LISTO: {n} muestras en {(time.time() - t0) / 60:.1f} min | validas para el profesor {100 * labels[:n, 6].mean():.0f} % | "
          f"carreras {len(eps)} terminadas {len(fin)}", flush=True)
    for c in conns:
        try:
            c.send(("close", None))
        except Exception:
            pass
    for p in procs:
        p.join(timeout=15)
        if p.is_alive():
            p.terminate()


if __name__ == "__main__":
    main()
