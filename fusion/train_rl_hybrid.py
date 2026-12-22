"""MIXTURA profesor-estudiante -> RL. Parte del modelo imitado (DAgger) y lo afina con PPO.

Piezas (y de donde salen):
- Actor: la misma FusionNet, solo RGB. Critico ASIMETRICO con estado privilegiado (pista por delante, obstaculos, items y
  rivales); solo existe en entrenamiento (Gran Turismo: arXiv 2406.12563, 2504.09021).
- CALENTAMIENTO: primero se entrena solo el critico con el actor congelado (arXiv 2403.12203).
- COMPUERTA de rendimiento: cada N iteraciones se evalua la politica determinista en pistas y semillas fijas; si mejora se
  guarda como mejor y sube la tasa de aprendizaje del actor, si empeora repetidamente se VUELVE a los mejores pesos y se
  baja (adaptacion de 2403.12203, que condiciona las actualizaciones al rendimiento).
- Recompensa con progreso, adelantamientos, castigo a platanos/chicles/salidas/choques y premio al uso util de objetos.
- Penalizacion KL suave hacia el modelo imitado.

Uso: python fusion/train_rl_hybrid.py --init fusion/weights/v15L_bc.pt --out fusion/weights/rl_hyb.pt --hours 12
     (relanzar con --resume continua donde quedo)
"""
import argparse
import copy
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from actionnet import RescueRule  # noqa: E402
from model import load_fusion  # noqa: E402
from rl_env import AGGRESSIVE_REWARD, CRITIC_DIM, TRACKS, W as PESOS, worker  # noqa: E402


class Critic(nn.Module):
    def __init__(self, dim=CRITIC_DIM, hid=512):
        super().__init__()
        layers, d = [], dim
        for _ in range(3):
            layers += [nn.Linear(d, hid), nn.LayerNorm(hid), nn.SiLU()]
            d = hid
        self.net = nn.Sequential(*layers, nn.Linear(hid, 1))
        with torch.no_grad():
            self.net[-1].weight.mul_(0.1); self.net[-1].bias.zero_()

    def forward(self, x):
        return self.net(x).squeeze(-1)


def log_probs(net, out, z, b):
    """out [B,7], z [B], b [B,5] (accel, brake, nitro, drift, fire) -> lp_main (steer+accel+brake), lp_skill, entropia.
    'rescue' no se explora: se ejecuta solo si el modelo base lo pide."""
    mean, logits = out[:, 0], net.act_logits(out)[:, 1:6]
    std = net.log_std.exp()
    lp_steer = (-0.5 * ((z - mean) / std) ** 2 - net.log_std - 0.5 * math.log(2 * math.pi)
                - torch.log(1 - torch.tanh(z) ** 2 + 1e-6))
    lpb = -F.binary_cross_entropy_with_logits(logits, b, reduction="none")
    p = torch.sigmoid(logits)
    ent = (net.log_std + 0.5 * math.log(2 * math.pi * math.e)) + \
          (-(p * torch.log(p + 1e-8) + (1 - p) * torch.log(1 - p + 1e-8))).sum(1)
    return lp_steer + lpb[:, :2].sum(1), lpb[:, 2:].sum(1), ent


def flatten(model):
    if hasattr(model, "gru"):
        model.gru.flatten_parameters()


def actions_from(steer, b, rescue):
    return [{"steer": float(s), "acceleration": float(x[0]), "brake": bool(x[1]), "nitro": bool(x[2]), "drift": bool(x[3]),
             "fire": bool(x[4]), "rescue": bool(r)} for s, x, r in zip(steer, b, rescue)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", default="fusion/weights/rl_hyb.pt")
    ap.add_argument("--config", default="configs/evaluation.json")
    ap.add_argument("--envs", type=int, default=10)
    ap.add_argument("--steps-per-env", type=int, default=256)
    ap.add_argument("--hours", type=float, default=12.0)
    ap.add_argument("--max-iters", type=int, default=1_000_000)
    ap.add_argument("--warmup-min", type=int, default=30, help="iteraciones minimas solo-critico")
    ap.add_argument("--warmup-max", type=int, default=100)
    ap.add_argument("--warmup-ev", type=float, default=0.6, help="varianza explicada que permite terminar el calentamiento")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--critic-epochs", type=int, default=6)
    ap.add_argument("--minibatch", type=int, default=128)
    ap.add_argument("--lr-enc", type=float, default=1e-6)
    ap.add_argument("--lr-head", type=float, default=1e-5)
    ap.add_argument("--lr-critic", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.997, help="horizonte ~11 s a 30 Hz")
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.15)
    ap.add_argument("--target-kl", type=float, default=0.02)
    ap.add_argument("--ent", type=float, default=0.0005)
    ap.add_argument("--kl-main", type=float, default=0.01)
    ap.add_argument("--kl-skill", type=float, default=0.001)
    ap.add_argument("--reward-scale", type=float, default=0.2)
    ap.add_argument("--log-std", type=float, default=-2.0)
    ap.add_argument("--nitro-bias", type=float, default=0.7, help="sesgo de exploracion al logit de nitro")
    ap.add_argument("--fire-bias", type=float, default=2.0, help="sesgo de exploracion al logit de fire (sin item no hace nada)")
    ap.add_argument("--train-seconds", type=float, default=150.0)
    ap.add_argument("--train-laps", type=int, default=3)
    ap.add_argument("--eval-laps", type=int, default=1, help="vueltas de cada carrera de evaluacion (3 = competicion)")
    ap.add_argument("--reanchor", default=None,
                    help="al reanudar (una sola vez): el actor vuelve a este checkpoint, que pasa a ser la referencia de la compuerta")
    ap.add_argument("--eval-seconds", type=float, default=150.0)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--eval-tracks", type=int, default=len(TRACKS))
    ap.add_argument("--margin", type=float, default=0.05, help="caida de puntaje que cuenta como empeorar")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--sync-dir", default=None, help="rondas con promedio entre equipos: carpeta de intercambio")
    ap.add_argument("--sync-start", type=float, default=0.0, help="hora unix comun en que empieza la primera ronda")
    ap.add_argument("--sync-period", type=float, default=900.0, help="duracion de cada ronda en segundos")
    ap.add_argument("--bc-coef", type=float, default=0.0,
                    help="RL con demostraciones: peso de imitar al profesor privilegiado en vivo durante la actualizacion (0 = no)")
    ap.add_argument("--reverse-frac", type=float, default=0.0, help="fraccion de episodios en sentido contrario (recorridos nuevos)")
    ap.add_argument("--augment", action="store_true", help="variar luz, contraste y color por episodio al entrenar")
    ap.add_argument("--eval-reverse", action="store_true", help="la segunda repeticion de la evaluacion va en sentido contrario")
    ap.add_argument("--rebase", default=None,
                    help="al reanudar (una sola vez): mide este checkpoint como nueva referencia SIN perder el actor entrenado")
    ap.add_argument("--two-groups", action="store_true", help="simuladores en dos grupos que se turnan (mas rapido)")
    ap.add_argument("--fast-render", action="store_true", help="dibujar solo el ultimo subpaso de cada decision")
    ap.add_argument("--bc-drift", action="store_true", help="con N2, imitar tambien el derrape del profesor")
    ap.add_argument("--eval-repeats", type=int, default=1, help="semillas por pista en cada evaluacion")
    ap.add_argument("--reward-preset", choices=["aggressive"], help="receta G3 con esquivas laterales, rebases y busqueda de cajas")
    ap.add_argument("--reward", nargs="*", default=[], help="cambios de pesos de recompensa: clave=valor")
    ap.add_argument("--hard-tracks", nargs="*", default=[])
    ap.add_argument("--hard-frac", type=float, default=0.0, help="fraccion de episodios en las pistas dificiles")
    ap.add_argument("--patience", type=int, default=90, help="pasos casi parado antes de cortar un episodio de entrenamiento")
    ap.add_argument("--score-pos", type=float, default=0.03, help="peso de cada puesto en el puntaje de la compuerta")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_path = out_path.with_name(out_path.stem + "_best.pt")
    state_path = Path(str(out_path) + ".state")
    metrics = ROOT / "logs" / f"{out_path.stem}_eval.jsonl"
    metrics.parent.mkdir(parents=True, exist_ok=True)

    net = load_fusion(args.init, dev)
    with torch.no_grad():
        net.logit_bias[3] += args.nitro_bias      # 0 steer, 1 accel, 2 brake, 3 nitro, 4 drift, 5 fire, 6 rescue
        net.logit_bias[5] += args.fire_bias
        net.log_std.fill_(args.log_std)
    ref = copy.deepcopy(net).eval()
    flatten(ref)
    for p in ref.parameters():
        p.requires_grad_(False)
    net.train()
    for m in net.modules():     # BN con estadisticas fijas y sin dropout; la GRU de cuDNN necesita train() para el backward
        if isinstance(m, (nn.BatchNorm2d, nn.Dropout)):
            m.eval()
    critic = Critic().to(dev)
    enc_ids = {id(p) for p in net.features.parameters()}
    head = [p for p in net.parameters() if id(p) not in enc_ids]

    def new_actor_opt():
        return torch.optim.Adam([{"params": list(net.features.parameters()), "lr": args.lr_enc, "base": args.lr_enc},
                                 {"params": head, "lr": args.lr_head, "base": args.lr_head}])

    opt_a, opt_c = new_actor_opt(), torch.optim.Adam(critic.parameters(), lr=args.lr_critic)
    S = dict(it=0, elapsed=0.0, actor_start=None, best=None, base=None, lr_scale=1.0, bad=0)

    def ckpt():
        return net.checkpoint(S["it"])

    if args.resume and state_path.exists():
        st = torch.load(state_path, map_location=dev, weights_only=False)
        net.load_state_dict(st["actor"]); critic.load_state_dict(st["critic"])
        opt_a.load_state_dict(st["opt_a"]); opt_c.load_state_dict(st["opt_c"])
        S = st["S"]
        print(f"reanudado en iteracion {S['it']} ({S['elapsed'] / 3600:.2f} h previas)", flush=True)
    else:
        torch.save(ckpt(), best_path)

    def save_state():
        torch.save({"actor": net.state_dict(), "critic": critic.state_dict(), "opt_a": opt_a.state_dict(),
                    "opt_c": opt_c.state_dict(), "S": S}, str(state_path) + ".tmp")
        Path(str(state_path) + ".tmp").replace(state_path)

    N, T = args.envs, args.steps_per_env
    cfg = str(Path(args.config) if Path(args.config).is_absolute() else ROOT / args.config)
    ctx_mp = mp.get_context("spawn")
    reward = dict(AGGRESSIVE_REWARD) if args.reward_preset == "aggressive" else {}
    reward.update({k: float(v) for k, v in (x.split("=", 1) for x in args.reward)})
    unknown = set(reward) - set(PESOS)
    if unknown:
        raise SystemExit(f"pesos de recompensa desconocidos: {unknown}")
    opts = dict(reward=reward, hard_tracks=args.hard_tracks, hard_frac=args.hard_frac, teacher=args.bc_coef > 0, fast_render=args.fast_render, eval_laps=args.eval_laps, reverse_frac=args.reverse_frac, augment=args.augment,
                obs=getattr(net, "arch", ""), resize=getattr(net, "resize", "mean"), patience=args.patience, all_laps=True)
    conns, procs = [], []
    for i in range(N):
        a, b = ctx_mp.Pipe()
        p = ctx_mp.Process(target=worker, daemon=False,
                           args=(b, cfg, args.seed + 1000 * i + S["it"] + 1, args.train_seconds, args.train_laps, args.eval_seconds, opts))
        p.start(); b.close()
        conns.append(a); procs.append(p)
    is_n2 = getattr(net, "arch", "") == "actionnet"
    hist = [net.new_history() for _ in range(N)]
    rules = [RescueRule() for _ in range(N)]
    cf_now = np.zeros((N, CRITIC_DIM), np.float32)
    demo_now = np.zeros((N, 7), np.float32)

    def take(i, m, new_hist=False):
        if new_hist:
            hist[i] = net.new_history()
            rules[i].reset()
        hist[i].add(m["small"]); cf_now[i] = m["cf"]; demo_now[i] = m.get("demo", 0.0)

    def rescue_flags(ids, p):
        if is_n2:     # misma regla que el agente original (umbral 0.7, 3 seguidas, espera)
            return [rules[i].update(float(x), hist[i].window()) for i, x in zip(ids, p)]
        return [bool(x > 0.5) for x in p]

    for i, c in enumerate(conns):
        take(i, c.recv(), True)
    print(f"{N} simuladores listos; {N * T} muestras por iteracion; critico privilegiado de {CRITIC_DIM} variables", flush=True)

    def forward(model, w):
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            out = model(w)["act"][:, -1]
        return out.float()

    @torch.no_grad()
    def evaluate():
        """Politica determinista (umbrales del agente) en pistas y semillas fijas -> {pista: dict}."""
        jobs = [(t, 9_000_000 + 1000 * r + j, bool(args.eval_reverse and r % 2 == 1)) for r in range(args.eval_repeats)
                for j, t in enumerate(TRACKS[:args.eval_tracks])]
        largas = ["volcano_island", "stk_enterprise", "fortmagma", "black_forest", "gran_paradiso_island", "ravenbridge_mansion",
                  "xr591", "cocoa_temple", "minigolf", "cornfield_crossing", "snowmountain"]
        jobs.sort(key=lambda j: largas.index(j[0]) if j[0] in largas else len(largas))
        pending, busy, res, tries = list(jobs), {}, {}, {}
        print(f"EVALUANDO it{S['it']} | {len(jobs)} carreras", flush=True)

        def assign(i):
            if pending:
                job = pending.pop(0)
                conns[i].send(("eval", job))
                take(i, conns[i].recv(), True)
                busy[i] = job

        first = []
        for i in range(N):                       # primera tanda: pedir todos los reinicios y luego recogerlos
            if pending:
                busy[i] = pending.pop(0)
                conns[i].send(("eval", busy[i]))
                first.append(i)
        for i in first:
            take(i, conns[i].recv(), True)
        while busy:
            ids = sorted(busy)
            w = torch.from_numpy(np.stack([hist[i].window() for i in ids])).to(dev)
            out = forward(net, w)
            p = torch.sigmoid(net.act_logits(out)[:, 1:]).cpu().numpy()
            accel = p[:, 0] if net.accel_continuous else (p[:, 0] > 0.4)
            b = np.stack([accel, p[:, 1] > 0.5, p[:, 2] > 0.5, p[:, 3] > 0.5, p[:, 4] > 0.5], axis=1).astype(np.float32)
            acts = actions_from(torch.tanh(out[:, 0]).cpu().numpy(), b, rescue_flags(ids, p[:, 5]))
            for i, a in zip(ids, acts):
                conns[i].send(("step", a))
            for i in ids:
                m = conns[i].recv()
                if m["done"]:
                    job = busy.pop(i)
                    if m["ep"] is None:                     # el motor cayo: se reintenta (hasta 2 veces)
                        tries[job] = tries.get(job, 0) + 1
                        if tries[job] <= 2:
                            pending.append(job)
                    else:
                        res[job] = m["ep"]
                        print(f"CARRERA {len(res)}/{len(jobs)} | {job[0]} {'reversa' if job[2] else 'normal'} | "
                              f"puesto={m['ep']['pos']} terminada={int(m['ep']['finished'])}", flush=True)
                    assign(i)
                else:
                    take(i, m)
            for i in range(N):
                if i not in busy and pending:
                    assign(i)
        for c in conns:                                     # volver a entrenar (reinicios en paralelo)
            c.send(("train", None))
        for i, c in enumerate(conns):
            take(i, c.recv(), True)
        return res

    def speed(e):
        secs = e["steps"] / 30.0 if e["finished"] else args.eval_seconds
        return max(e["distance"], 0.0) / max(secs, 1.0)

    def vkey(k):                      # pista y sentido
        return f"{k[0]}|{int(k[2])}"

    def base_of(runs):
        return dict(v={q: float(np.mean([speed(e) for k, e in runs if vkey(k) == q])) for q in {vkey(k) for k, _ in runs}},
                    pos=float(np.mean([e["pos"] for _, e in runs])))

    def split(res):
        return " | ".join(f"{name} puesto={np.mean([e['pos'] for e in g]):.2f} term={sum(e['finished'] for e in g)}/{len(g)}"
                          for name, g in (("normal", [e for k, e in res.items() if not k[2]]),
                                          ("reversa", [e for k, e in res.items() if k[2]])) if g)

    def summarize(res):
        d = dict(finished=sum(e["finished"] for e in res.values()), n=len(res),
                 pos=float(np.mean([e["pos"] for e in res.values()])), v=float(np.mean([speed(e) for e in res.values()])),
                 hazards=float(np.mean([e.get("hazards", 0) for e in res.values()])),
                 items=float(np.mean([e.get("item_uses", 0) for e in res.values()])))
        if S["base"] is not None:
            rel = [min(speed(e) / max(S["base"]["v"][vkey(k)], 1.0), 1.5) for k, e in res.items() if vkey(k) in S["base"]["v"]]
            d["score"] = float(np.mean(rel) - args.score_pos * (d["pos"] - S["base"]["pos"]))
        return d

    def fmt(d):
        return (f"puntaje={d.get('score', 1.0):.3f} terminadas={d['finished']}/{d['n']} puesto={d['pos']:.2f} v={d['v']:.2f} m/s "
                f"platanos={d['hazards']:.2f} objetos={d['items']:.2f}")

    def log_metric(kind, d):
        with open(metrics, "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(kind=kind, it=S["it"], hours=S["elapsed"] / 3600, **d)) + "\n")

    t_start, elapsed0 = time.time(), S["elapsed"]
    ev_hist = []
    if args.rebase and S.get("rebase") != args.rebase:
        actual = {k: v.detach().clone() for k, v in net.state_dict().items()}
        net.load_state_dict(load_fusion(args.rebase, dev).state_dict())
        flatten(net)
        with torch.no_grad():
            net.log_std.fill_(args.log_std)
        torch.save(ckpt(), best_path)
        print(f"NUEVA REFERENCIA {args.rebase} (iteracion {S['it']}); midiendola en las pistas de evaluacion", flush=True)
        r1 = evaluate()
        S.update(base=base_of(list(r1.items())), best=1.0, bad=0, actor_start=S["it"], rebase=args.rebase)
        d = summarize(r1)
        print(f"LINEA BASE | {fmt(d)} || {split(r1)}", flush=True)
        log_metric("base", d)
        net.load_state_dict(actual)             # se sigue entrenando el actor que ya habia
        flatten(net)
        S["elapsed"] = elapsed0 + time.time() - t_start
        save_state()

    if args.reanchor and S.get("anchor") != args.reanchor:
        # volver a un modelo medido como mejor: actor y optimizador nuevos, critico conservado, linea base nueva
        net.load_state_dict(load_fusion(args.reanchor, dev).state_dict())
        flatten(net)
        with torch.no_grad():
            net.log_std.fill_(args.log_std)
        opt_a = new_actor_opt()
        torch.save(ckpt(), best_path)
        print(f"REANCLADO en {args.reanchor} (iteracion {S['it']}); midiendo su linea base con {args.eval_laps} vueltas", flush=True)
        r1 = evaluate()
        S.update(base=base_of(list(r1.items())), best=1.0, bad=0, lr_scale=1.0, actor_start=S["it"], anchor=args.reanchor)
        d = summarize(r1)
        print(f"LINEA BASE | {fmt(d)}", flush=True)
        log_metric("base", d)
        S["elapsed"] = elapsed0 + time.time() - t_start
        save_state()
    while S["it"] < args.max_iters and elapsed0 + time.time() - t_start < args.hours * 3600:
        warm = S["actor_start"] is None
        t0 = time.time()
        W = torch.zeros((N, T, *net.obs_shape), dtype=torch.uint8, device=dev)
        Z = torch.zeros(N, T, device=dev); B = torch.zeros(N, T, 5, device=dev)
        LP = torch.zeros(N, T, device=dev); R = torch.zeros(N, T, device=dev); D = torch.zeros(N, T, device=dev)
        V = torch.zeros(N, T, device=dev); CF = torch.zeros(N, T, CRITIC_DIM, device=dev)
        DM = torch.zeros(N, T, 7, device=dev)
        eps = []
        # DOS GRUPOS (--two-groups): mientras un grupo simula se decide para el otro. La politica no cambia durante la
        # recoleccion, asi que los datos son los mismos de PPO sincrono; solo se solapan las esperas.
        half = N // 2
        groups = [slice(0, half), slice(half, N)] if args.two_groups else [slice(0, N)]
        KLP = torch.zeros(N, T, device=dev)

        def act(g, t):
            ids = range(N)[g]
            w = torch.from_numpy(np.stack([hist[i].window() for i in ids])).to(dev)
            cf = torch.from_numpy(cf_now[g].copy()).to(dev)
            W[g, t], CF[g, t] = w, cf
            DM[g, t] = torch.from_numpy(demo_now[g].copy()).to(dev)
            with torch.no_grad():
                out, outr = forward(net, w), forward(ref, w)
                z = out[:, 0] + net.log_std.exp() * torch.randn_like(out[:, 0])
                logits = net.act_logits(out)[:, 1:]
                b = torch.bernoulli(torch.sigmoid(logits[:, :5]))
                lpm, lpk, _ = log_probs(net, out, z, b)
                rm, rk, _ = log_probs(ref, outr, z, b)
                V[g, t] = critic(cf)
                rescue = rescue_flags(ids, torch.sigmoid(logits[:, 5]).cpu().numpy())
            if not warm:
                KLP[g, t] = (args.kl_main * (lpm - rm) + args.kl_skill * (lpk - rk)).clamp(-1.0, 1.0)
            Z[g, t], B[g, t], LP[g, t] = z, b, lpm + lpk
            for i, a in zip(ids, actions_from(torch.tanh(z).cpu().numpy(), b.cpu().numpy(), rescue)):
                conns[i].send(("step", a))

        def collect(g, t):
            ids = range(N)[g]
            res = [conns[i].recv() for i in ids]
            r = torch.tensor([m["r"] for m in res], device=dev, dtype=torch.float32) * args.reward_scale - KLP[g, t]
            for j, m in enumerate(res):
                if m["trunc"]:      # corte por tiempo: se arrastra el valor del estado final
                    with torch.no_grad():
                        r[j] += args.gamma * critic(torch.from_numpy(m["cf_final"]).to(dev)[None])[0]
            R[g, t] = r
            D[g, t] = torch.tensor([float(m["done"]) for m in res], device=dev)
            for i, m in zip(ids, res):
                take(i, m, m["done"])
                if m["ep"]:
                    eps.append(m["ep"])

        for g in groups:
            act(g, 0)
        for t in range(T):
            for g in groups:
                collect(g, t)
                if t < T - 1:
                    act(g, t + 1)
        t_roll = time.time() - t0
        with torch.no_grad():
            last_v = critic(torch.from_numpy(cf_now.copy()).to(dev))
        adv, gae = torch.zeros(N, T, device=dev), torch.zeros(N, device=dev)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else V[:, t + 1]
            delta = R[:, t] + args.gamma * nv * (1 - D[:, t]) - V[:, t]
            gae = delta + args.gamma * args.lam * (1 - D[:, t]) * gae
            adv[:, t] = gae
        ret = adv + V
        ev = float(1 - (ret - V).var() / (ret.var() + 1e-8))
        ret, adv_n = ret.reshape(-1), ((adv - adv.mean()) / (adv.std() + 1e-8)).reshape(-1)
        Wf, Zf, Bf = W.reshape(N * T, *net.obs_shape), Z.reshape(-1), B.reshape(N * T, 5)
        LPf, CFf = LP.reshape(-1), CF.reshape(N * T, CRITIC_DIM)
        DMf, bc_sum, bc_n = DM.reshape(N * T, 7), 0.0, 0
        # critico (siempre)
        for _ in range(args.critic_epochs):
            perm = torch.randperm(N * T, device=dev)
            for i in range(0, N * T, 256):
                mb = perm[i:i + 256]
                loss = F.smooth_l1_loss(critic(CFf[mb]), ret[mb])
                opt_c.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                opt_c.step()
        # actor (solo tras el calentamiento)
        approx_kl = 0.0
        if not warm:
            for g in opt_a.param_groups:
                g["lr"] = g["base"] * S["lr_scale"]
            stop = False
            for _ in range(args.epochs):
                perm = torch.randperm(N * T, device=dev)
                for i in range(0, N * T, args.minibatch):
                    mb = perm[i:i + args.minibatch]
                    out = forward(net, Wf[mb])
                    lpm, lpk, ent = log_probs(net, out, Zf[mb], Bf[mb])
                    logr = lpm + lpk - LPf[mb]
                    ratio = logr.exp()
                    with torch.no_grad():
                        approx_kl = float(((ratio - 1) - logr).mean())
                    if approx_kl > args.target_kl:
                        stop = True
                        break
                    pg = -torch.min(ratio * adv_n[mb], ratio.clamp(1 - args.clip, 1 + args.clip) * adv_n[mb]).mean()
                    loss = pg - args.ent * ent.mean()
                    if args.bc_coef > 0:            # imitar al profesor en los mismos cuadros
                        d = DMf[mb]
                        ls = F.smooth_l1_loss(torch.tanh(out[:, 0]), d[:, 0], beta=0.2, reduction="none")
                        pos = torch.tensor([1.0, 3.0, 3.0, 1.0, 3.0], device=dev)     # freno, nitro y objeto son raros
                        # N2 ya usa nitro y objetos a su manera: solo se imita la conduccion (acelerar y freno)
                        mask = torch.tensor([1.0, 1.0, 0.0, float(args.bc_drift), 0.0] if is_n2 else [1.0] * 5, device=dev)
                        lb = (F.binary_cross_entropy_with_logits(net.act_logits(out)[:, 1:6], d[:, 1:6], pos_weight=pos,
                                                                 reduction="none") * mask).sum(-1) / mask.sum()
                        bc = ((5.0 * ls + lb) * d[:, 6]).sum() / d[:, 6].sum().clamp_min(1.0)
                        loss = loss + args.bc_coef * bc
                        bc_sum, bc_n = bc_sum + float(bc.detach()), bc_n + 1
                    opt_a.zero_grad(set_to_none=True); loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    opt_a.step()
                    with torch.no_grad():
                        net.log_std.clamp_(-3.0, -1.3)
                if stop:
                    break
        S["it"] += 1
        ev_hist.append(ev)
        S["elapsed"] = elapsed0 + time.time() - t_start
        msg = (f"iter {S['it']:4d} {'CALENT' if warm else 'ACTOR '} | {N * T / t_roll:5.1f} pasos/s | R/paso={R.mean().item():.4f} "
               f"EV={ev:.2f} kl={approx_kl:.4f} std={net.log_std.exp().item():.3f} lr x{S['lr_scale']:.2f} | eps={len(eps)}")
        if eps:
            s = lambda k: sum(e.get(k, 0) for e in eps)
            msg += (f" dist={np.mean([e['distance'] for e in eps]):.0f}m fin={s('finished')} atasco={s('stuck')} "
                    f"platanos={s('hazards')} choques={s('crashes')} objetos={s('item_uses')} utiles={s('good_uses')} recoge={s('picks')} "
                    f"derrape={s('drift_steps')} rescates={s('rescues')} puesto={np.mean([e['pos'] for e in eps]):.1f}"
                    f" esquivas={s('dodges'):.0f} golpes={s('hits'):.0f} aciertos={s('strikes'):.0f} salidas={s('escapes'):.0f} ganados={s('rank_gain'):.0f}")
            if any(reward.get(k, 0.0) for k in ("avoid_side", "vehicle_contact", "pass_side")):
                msg += (f" rebases_laterales={s('side_passes'):.0f} contactos_kart={s('vehicle_contacts'):.0f}"
                        f" despeje_lateral={s('lateral_clearance'):.2f} acercamiento_cajas={s('box_seek'):.2f}")
        if bc_n:
            msg += f" | imitacion={bc_sum / bc_n:.3f}"
        print(msg, flush=True)
        torch.save(ckpt(), out_path)

        # fin del calentamiento -> linea base (el actor aun es el inicial)
        if warm and (S["it"] >= args.warmup_max or (S["it"] >= args.warmup_min and np.mean(ev_hist[-5:]) >= args.warmup_ev)):
            r1, r2 = evaluate(), evaluate()
            runs = list(r1.items()) + list(r2.items())
            S["base"] = base_of(runs)
            for rr in (r1, r2):
                d = summarize(rr)
                print(f"LINEA BASE | {fmt(d)} || {split(rr)}", flush=True)
                log_metric("base", d)
            S["best"], S["actor_start"] = 1.0, S["it"]
            torch.save(ckpt(), best_path)
        # compuerta de rendimiento
        elif not warm and (S["it"] - S["actor_start"]) % args.eval_every == 0:
            re_ev = evaluate()
            d = summarize(re_ev)
            print(f"DETALLE it{S['it']} | {split(re_ev)}", flush=True)
            torch.save(ckpt(), out_path.with_name(f"{out_path.stem}_it{S['it']}.pt"))
            if d["score"] > S["best"]:
                S["best"], S["bad"] = d["score"], 0
                S["lr_scale"] = min(S["lr_scale"] * 1.3, 3.0)
                torch.save(ckpt(), best_path)
                verdict = "MEJOR -> guardado, sube lr"
            elif d["score"] < min(S["best"], 1.0) - args.margin:
                S["bad"] += 1
                S["lr_scale"] = max(S["lr_scale"] * 0.7, 0.25)
                verdict = f"peor ({S['bad']}/2), baja lr"
                if S["bad"] >= 2:
                    net.load_state_dict(torch.load(best_path, map_location=dev, weights_only=False)["model"])
                    flatten(net)
                    opt_a = new_actor_opt()
                    S["bad"] = 0
                    verdict = "peor dos veces -> VUELTA a los mejores pesos"
            else:
                S["bad"], verdict = 0, "sin cambio claro"
            print(f"EVAL it{S['it']} | {fmt(d)} | mejor={S['best']:.3f} | {verdict}", flush=True)
            log_metric("eval", d)
        if args.sync_dir:     # al cerrar cada ronda se envia el actor; cuando llega el promedio, reemplaza al actor
            sync = Path(args.sync_dir)
            sync.mkdir(parents=True, exist_ok=True)
            ronda = int((time.time() - args.sync_start) // args.sync_period)
            if ronda >= 1 and S.get("sync_sent", 0) < ronda:
                torch.save(ckpt(), sync / "out.tmp")
                (sync / "out.tmp").replace(sync / f"out_r{ronda}.pt")
                S["sync_sent"] = ronda
                print(f"RONDA {ronda}: copia enviada (iteracion {S['it']})", flush=True)
            k = max((int(p.stem.split("_r")[1]) for p in sync.glob("global_r*.pt")), default=0)
            ck = None
            if k > S.get("sync_loaded", 0):
                try:                                    # aun se esta escribiendo o llego incompleto: en la siguiente
                    ck = torch.load(sync / f"global_r{k}.pt", map_location=dev, weights_only=True)
                except (OSError, RuntimeError, EOFError) as exc:
                    print(f"RONDA {k}: promedio aun no legible ({type(exc).__name__}); se reintenta", flush=True)
            if ck is not None:
                net.load_state_dict(ck["model"], strict=False)
                flatten(net)
                S["sync_loaded"] = k
                print(f"RONDA {k}: cargado el promedio (iteracion {S['it']})", flush=True)
        S["elapsed"] = elapsed0 + time.time() - t_start
        save_state()

    print("RL hibrido terminado:", out_path, "| mejor:", best_path, flush=True)
    for c in conns:
        try:
            c.send(("close", None))
        except Exception:
            pass
    for p in procs:
        p.join(timeout=30)
        if p.is_alive():
            p.terminate()


if __name__ == "__main__":
    main()
