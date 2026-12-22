"""PPO PARALELO con recompensa moldeada (castiga lo que sale mal, premia consumibles y lanzables).

N simuladores en procesos separados avanzan a la vez sobre pistas distintas; la politica (un solo modelo, solo RGB)
decide por lotes y aprende de todos los ejemplos simultaneos. Recompensa (solo para entrenar; el actor nunca ve el
estado privilegiado):
  + progreso, llegada, vueltas
  - tiempo, fuera de pista, PARADO sostenido (> 0.5 s), REVERSA sostenida (> 1.5 s), CHOQUE (caida brusca de velocidad),
    ACAPARAR un item (> 6 s sin usarlo), atasco (3 s parado -> termina el episodio)
  + usar un item, y mas si hay un rival ADELANTE a 2-45 m (lanzable con blanco), recoger nitro/cajas, nitro con efecto real
Penalizacion KL hacia el modelo inicial (congelado), mas fuerte en steer/accel/brake que en nitro/derrape/fire/rescue.

Uso: python fusion/train_ppo_vec.py --init fusion/weights/v11L_bc.pt --out fusion/weights/v12_rl.pt --envs 6 --hours 5
"""
import argparse
import copy
import multiprocessing as mp
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import History, downsample, load_fusion  # noqa: E402
from train_ppo import NOOP, Critic, critic_features, kart_of, log_probs, to_action  # noqa: E402

ALL_TRACKS = ["abyss", "black_forest", "candela_city", "cocoa_temple", "cornfield_crossing", "fortmagma",
              "gran_paradiso_island", "hacienda", "lighthouse", "minigolf", "olivermath", "ravenbridge_mansion",
              "sandtrack", "scotland", "snowmountain", "snowtuxpeak", "stk_enterprise", "volcano_island",
              "xr591", "zengarden"]   # sin 'mines' (hace caer el motor)
W_DEFAULT = dict(offroad=0.05, stall=0.05, rev=0.04, hoard=0.01, item=0.3, aim=0.7, nitro=0.04, pick=0.3, drift=0.01)


def shaped_reward(k0, k1, act, state, ctx, w):
    """Recompensa por paso de politica (2 ticks). -> (total, dict de terminos). Actualiza los contadores de ctx."""
    raw = float(k1["overall_distance"] - k0["overall_distance"])
    dd = 0.0 if abs(raw) > 20.0 else float(np.clip(raw, -4.0, 4.0))   # el salto de overall_distance al salir no es progreso
    on_road = bool(k1["is_on_road"])
    v0, v1 = float(k0["speed"]), float(k1["speed"])
    st = ctx["stats"]
    t = defaultdict(float)
    t["progress"] = 0.1 * dd
    t["time"] = -0.005
    if not on_road:
        t["offroad"] = -w["offroad"]
    t["lap"] = 2.0 * (k1["finished_laps"] - k0["finished_laps"])
    if k1["has_finished_race"] and not k0["has_finished_race"]:
        t["finish"] = 10.0 + float(8 - k1["position"])
    # --- castigos: parado, reversa sostenida, choque, acaparar item
    ctx["stall_n"] = ctx["stall_n"] + 1 if abs(v1) < 1.0 else 0
    if ctx["stall_n"] > 15:                       # > 0.5 s casi detenido
        t["stall"] = -w["stall"]; st["stall_steps"] += 1
    ctx["neg_n"] = ctx["neg_n"] + 1 if v1 < -1.0 else 0
    if ctx["neg_n"] > 45:                         # > 1.5 s yendo hacia atras (salir de un atasco dura menos)
        t["reverse"] = -w["rev"]; st["rev_steps"] += 1
    dv = v0 - v1
    if v0 > 8.0 and dv > 6.0:                     # caida brusca de velocidad = choque
        t["crash"] = -min(3.0, 0.1 * dv); st["crashes"] += 1
    num0, num1 = k0["powerup"]["num"], k1["powerup"]["num"]
    ctx["hold_n"] = ctx["hold_n"] + 1 if num1 > 0 else 0
    if ctx["hold_n"] > 180:                       # > 6 s con un item sin usar
        t["hoard"] = -w["hoard"]; st["hoard_steps"] += 1
    # --- premios: consumibles y lanzables
    if num1 < num0 and act["fire"]:
        t["item"] = w["item"]; st["item_uses"] += 1
        me = k1["overall_distance"]
        if any(o["id"] != k1["id"] and not o["has_finished_race"] and 2.0 < o["overall_distance"] - me < 45.0
               for o in state["karts"]):
            t["aim"] = w["aim"]; st["aim_uses"] += 1
    if num1 > num0:
        t["pick"] += w["pick"]; st["box_pick"] += 1
    if k1["energy"] > k0["energy"] + 0.5:
        t["pick"] += w["pick"]; st["nitro_pick"] += 1
    if act["nitro"] and k1["energy"] < k0["energy"] - 1e-3 and v1 > 10 and on_road:
        t["nitro"] = w["nitro"]; st["nitro_steps"] += 1
    if act["drift"] and abs(act["steer"]) > 0.4 and v1 > 10 and on_road:
        t["drift"] = w["drift"]; st["drift_steps"] += 1
    if act["rescue"]:
        st["rescues"] += 1
    return float(sum(t.values())), t


def env_worker(conn, config, tracks, episode_seconds, seed, w):
    """Un simulador en su propio proceso. Protocolo: recibe ('step', accion) y responde un dict; al terminar el episodio
    se reinicia solo (otra pista) y devuelve la primera observacion del nuevo episodio."""
    from stk_agent.config import RaceSettings
    from stk_agent.dataset import DRIVING_PHASES
    from stk_agent.env import TrainingEnv

    settings = RaceSettings.load(config).updated(max_seconds=episode_seconds, laps=1)
    rng = random.Random(seed)
    tr = list(tracks)
    box = {"env": TrainingEnv(settings, None, True), "ctx": None, "state": None}

    def new_episode():
        env = box["env"]
        while True:
            track = rng.choice(tr)
            try:
                rgb, info = env.reset(seed=rng.randrange(2 ** 31 - 1), options={"track": track, "laps": 1})
                break
            except Exception as e:  # pista que falla al cargar: se descarta
                print(f"[aviso] reset fallo en {track}: {e}", flush=True)
                if len(tr) > 1:
                    tr.remove(track)
        state, g = info["privileged"], 0
        while state["phase"] not in DRIVING_PHASES and g < 2000:   # READY/SET: sin control hasta GO
            rgb, _, _, _, info = env.step(NOOP)
            state, g = info["privileged"], g + 1
        box["ctx"] = dict(track=track, steps=0, ret=0.0, dist0=kart_of(state)["overall_distance"], slow=0, moved=False,
                          stall_n=0, neg_n=0, hold_n=0, stats=defaultdict(float))
        box["state"] = state
        return rgb, state

    rgb, state = new_episode()
    conn.send(dict(small=downsample(rgb), cf=critic_features(kart_of(state))))
    while True:
        try:
            cmd, action = conn.recv()
        except (EOFError, OSError):   # el proceso principal desaparecio: no dejar el simulador huerfano
            break
        if cmd == "close":
            break
        ctx = box["ctx"]
        try:
            k0 = kart_of(box["state"])
            rgb, _, term, trunc, info = box["env"].step(action)
            state = info["privileged"]
            box["state"] = state
            k1 = kart_of(state)
            r, _ = shaped_reward(k0, k1, action, state, ctx, w)
            ctx["steps"] += 1
            if ctx["steps"] == 1:
                ctx["dist0"] = k1["overall_distance"]
            ctx["ret"] += r
            ctx["moved"] = ctx["moved"] or k1["speed"] > 3.0
            ctx["slow"] = ctx["slow"] + 1 if k1["speed"] < 1.0 else 0
            stuck = (ctx["moved"] and ctx["slow"] >= 90) or (ctx["steps"] > 300 and not ctx["moved"])   # 3 s detenido
            if stuck:
                r -= 3.0
            done = bool(term or trunc or stuck)
            msg = dict(r=r, done=done, term=bool(term or stuck), trunc=bool(trunc and not (term or stuck)), ep=None)
            if done:
                msg["cf_final"] = critic_features(k1)
                msg["ep"] = dict(track=ctx["track"], ret=ctx["ret"], steps=ctx["steps"],
                                 distance=k1["overall_distance"] - ctx["dist0"], stuck=bool(stuck),
                                 finished=bool(k1["has_finished_race"]), **dict(ctx["stats"]))
                rgb, state = new_episode()
            msg["small"] = downsample(rgb)
            msg["cf"] = critic_features(kart_of(state))
            conn.send(msg)
        except Exception as e:   # el motor se cayo: se reinicia el simulador y se devuelve un fin de episodio neutro
            print(f"[aviso] simulador reiniciado: {e}", flush=True)
            try:
                box["env"].close()
            except Exception:
                pass
            box["env"] = TrainingEnv(settings, None, True)
            rgb, state = new_episode()
            conn.send(dict(r=0.0, done=True, term=True, trunc=False, ep=None, cf_final=critic_features(kart_of(state)),
                           small=downsample(rgb), cf=critic_features(kart_of(state))))
    try:
        box["env"].close()
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", default="fusion/weights/v12_rl.pt")
    ap.add_argument("--config", default="configs/evaluation.json")
    ap.add_argument("--tracks", nargs="+", default=ALL_TRACKS)
    ap.add_argument("--envs", type=int, default=6)
    ap.add_argument("--steps-per-env", type=int, default=256)
    ap.add_argument("--hours", type=float, default=5.0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatch", type=int, default=96)
    ap.add_argument("--lr-enc", type=float, default=3e-6)
    ap.add_argument("--lr-head", type=float, default=2e-5)
    ap.add_argument("--lr-critic", type=float, default=1e-3)
    ap.add_argument("--target-kl", type=float, default=0.05)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=0.001)
    ap.add_argument("--kl-main", type=float, default=0.02)
    ap.add_argument("--kl-skill", type=float, default=0.002)
    ap.add_argument("--episode-seconds", type=float, default=100.0)
    ap.add_argument("--max-iters", type=int, default=100000)
    ap.add_argument("--save-every", type=int, default=10, help="guarda ademas una copia <out>.itN cada N iteraciones")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nitro-bias", type=float, default=1.0, help="sesgo inicial al logit de nitro (explorar; sin energia es un no-op)")
    ap.add_argument("--fire-bias", type=float, default=2.0, help="sesgo inicial al logit de fire (explorar; sin item es un no-op)")
    for k, v in W_DEFAULT.items():
        ap.add_argument(f"--w-{k}", type=float, default=v)
    args = ap.parse_args()
    w = {k: getattr(args, f"w_{k}") for k in W_DEFAULT}

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = load_fusion(args.init, dev)
    ref = copy.deepcopy(net).eval()
    ref.gru.flatten_parameters()
    for p in ref.parameters():
        p.requires_grad_(False)
    critic = Critic().to(dev)
    if not args.resume:   # el modelo base casi nunca prueba nitro/fire; el sesgo hace que los pruebe y vea sus premios
        with torch.no_grad():
            net.logit_bias[3] += args.nitro_bias   # columnas de act_logits: 0 steer, 1 accel, 2 brake, 3 nitro, 4 drift, 5 fire, 6 rescue
            net.logit_bias[5] += args.fire_bias
    net.train()
    for m in net.modules():   # BN con estadisticas fijas y sin dropout; la GRU de cuDNN exige train() para el backward
        if isinstance(m, (nn.BatchNorm2d, nn.Dropout)):
            m.eval()
    enc_ids = {id(p) for p in net.features.parameters()}
    head = [p for p in net.parameters() if id(p) not in enc_ids]
    opt = torch.optim.Adam([{"params": net.features.parameters(), "lr": args.lr_enc}, {"params": head, "lr": args.lr_head},
                            {"params": critic.parameters(), "lr": args.lr_critic}])
    state_path = Path(str(args.out) + ".state")
    it0, elapsed0 = 0, 0.0
    if args.resume and state_path.exists():
        st = torch.load(state_path, map_location=dev, weights_only=False)
        net.load_state_dict(st["actor"]); critic.load_state_dict(st["critic"]); opt.load_state_dict(st["opt"])
        it0, elapsed0 = st["iter"], st["elapsed"]
        print(f"reanudado en iteracion {it0} ({elapsed0 / 3600:.2f} h previas)", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    N, T = args.envs, args.steps_per_env
    ctx_mp = mp.get_context("spawn")
    conns, procs = [], []
    for i in range(N):
        a, b = ctx_mp.Pipe()
        p = ctx_mp.Process(target=env_worker, args=(b, str(ROOT / args.config) if not Path(args.config).is_absolute() else args.config,
                                                    args.tracks, args.episode_seconds, args.seed + 1000 * i + it0, w), daemon=False)
        p.start()
        conns.append(a); procs.append(p)
    hist = [History() for _ in range(N)]
    cf_now = np.zeros((N, 7), np.float32)
    for i, c in enumerate(conns):
        m = c.recv()
        hist[i].add(m["small"]); cf_now[i] = m["cf"]
    print(f"{N} simuladores listos; {T} pasos por simulador y por iteracion ({N * T} muestras)", flush=True)

    t_start, budget = time.time(), args.hours * 3600 - elapsed0
    for it in range(it0, args.max_iters):
        if time.time() - t_start > budget:
            break
        W = torch.zeros((N, T, 9, 72, 128, 3), dtype=torch.uint8, device=dev)
        Z = torch.zeros(N, T, device=dev); Bt = torch.zeros(N, T, 6, device=dev)
        LPold = torch.zeros(N, T, device=dev); R = torch.zeros(N, T, device=dev); D = torch.zeros(N, T, device=dev)
        V = torch.zeros(N, T, device=dev); CF = torch.zeros(N, T, 7, device=dev)
        eps = []
        t0 = time.time()
        for t in range(T):
            w_t = torch.from_numpy(np.stack([h.window() for h in hist])).to(dev)
            W[:, t] = w_t
            cf = torch.from_numpy(cf_now).to(dev); CF[:, t] = cf
            with torch.no_grad():
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    out = net(w_t)["act"][:, -1].float()
                    outr = ref(w_t)["act"][:, -1].float()
                z = out[:, 0] + net.log_std.exp() * torch.randn_like(out[:, 0])
                b = torch.bernoulli(torch.sigmoid(net.act_logits(out)[:, 1:]))
                lps, lpm, lpk, _ = log_probs(net, out, z, b)
                rs, rm, rk, _ = log_probs(ref, outr, z, b)
                v = critic(cf)
            steer = torch.tanh(z).cpu().numpy(); bc = b.cpu().numpy()
            for i, c in enumerate(conns):
                c.send(("step", to_action(steer[i], bc[i])))
            res = [c.recv() for c in conns]
            r = torch.tensor([m["r"] for m in res], device=dev, dtype=torch.float32)
            r = r - (args.kl_main * (lps + lpm - rs - rm) + args.kl_skill * (lpk - rk))   # KL hacia el modelo inicial
            for i, m in enumerate(res):
                if m["trunc"]:   # limite de tiempo: se arrastra el valor del estado final
                    with torch.no_grad():
                        r[i] += args.gamma * critic(torch.from_numpy(m["cf_final"]).to(dev)[None])[0]
            Z[:, t], Bt[:, t], V[:, t] = z, b, v
            LPold[:, t], R[:, t] = lps + lpm + lpk, r
            D[:, t] = torch.tensor([float(m["done"]) for m in res], device=dev)
            for i, m in enumerate(res):
                if m["done"]:
                    hist[i] = History()
                hist[i].add(m["small"]); cf_now[i] = m["cf"]
                if m["ep"]:
                    eps.append(m["ep"])
        t_roll = time.time() - t0
        with torch.no_grad():
            last_v = critic(torch.from_numpy(cf_now).to(dev))
        adv = torch.zeros(N, T, device=dev)
        gae = torch.zeros(N, device=dev)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else V[:, t + 1]
            delta = R[:, t] + args.gamma * nv * (1 - D[:, t]) - V[:, t]
            gae = delta + args.gamma * args.lam * (1 - D[:, t]) * gae
            adv[:, t] = gae
        ret = (adv + V).reshape(-1)
        adv_n = ((adv - adv.mean()) / (adv.std() + 1e-8)).reshape(-1)
        Wf, Zf, Bf = W.reshape(N * T, 9, 72, 128, 3), Z.reshape(-1), Bt.reshape(N * T, 6)
        LPf, CFf = LPold.reshape(-1), CF.reshape(N * T, 7)
        stop, approx_kl = False, 0.0
        for _ in range(args.epochs):
            perm = torch.randperm(N * T, device=dev)
            for i in range(0, N * T, args.minibatch):
                mb = perm[i:i + args.minibatch]
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    out = net(Wf[mb])["act"][:, -1].float()
                lps, lpm, lpk, ent = log_probs(net, out, Zf[mb], Bf[mb])
                logr = lps + lpm + lpk - LPf[mb]
                ratio = logr.exp()
                pg = -torch.min(ratio * adv_n[mb], ratio.clamp(1 - args.clip, 1 + args.clip) * adv_n[mb]).mean()
                vloss = F.mse_loss(critic(CFf[mb]), ret[mb])
                loss = pg + 0.5 * vloss - args.ent * ent.mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(net.parameters()) + list(critic.parameters()), 0.5)
                opt.step()
                with torch.no_grad():
                    net.log_std.clamp_(-5.0, 1.0)
                    approx_kl = ((ratio - 1) - logr).mean().item()
                if approx_kl > args.target_kl:
                    stop = True
                    break
            if stop:
                break
        t_all = time.time() - t0
        msg = (f"iter {it + 1:4d} | {N * T / t_roll:5.1f} pasos/s (rollout) {N * T / t_all:5.1f} (total) | R/paso={R.mean().item():.4f} "
               f"V~{V.mean().item():.2f} kl={approx_kl:.4f} std={net.log_std.exp().item():.3f} | episodios={len(eps)}")
        if eps:
            s = lambda k: sum(e.get(k, 0) for e in eps)
            msg += (f" ret={np.mean([e['ret'] for e in eps]):.1f} dist={np.mean([e['distance'] for e in eps]):.0f}m "
                    f"fin={sum(e['finished'] for e in eps)} atasco={sum(e['stuck'] for e in eps)} "
                    f"| parado={s('stall_steps'):.0f} reversa={s('rev_steps'):.0f} choques={s('crashes'):.0f} acapara={s('hoard_steps'):.0f} "
                    f"| items={s('item_uses'):.0f} apuntados={s('aim_uses'):.0f} nitro={s('nitro_steps'):.0f} "
                    f"recoge={s('box_pick') + s('nitro_pick'):.0f} drift={s('drift_steps'):.0f}")
        print(msg, flush=True)
        ck = {"model": net.state_dict(), "epoch": it + 1, "horizon": net.horizon, "L": 8, "arch": net.arch, "hid": net.hid}
        torch.save(ck, args.out)
        if args.save_every and (it + 1) % args.save_every == 0:
            torch.save(ck, f"{args.out}.it{it + 1}")
        torch.save({"actor": net.state_dict(), "critic": critic.state_dict(), "opt": opt.state_dict(), "iter": it + 1,
                    "elapsed": elapsed0 + time.time() - t_start}, state_path)
    print("PPO paralelo terminado:", args.out, flush=True)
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
