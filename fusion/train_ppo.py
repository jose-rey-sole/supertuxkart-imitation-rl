"""PPO sobre MarioCar-F, inicializado desde BC.

- Actor: FusionNet (solo RGB). Steer ~ Normal pre-tanh; accel/brake/nitro/drift/fire/rescue ~ Bernoulli
  con el prior ya corregido (logit_bias), asi la exploracion de nitro/derrape/items parte de su
  frecuencia real en los datos humanos y no de las probabilidades infladas por pos_weight.
- Critico independiente (MLP) con estado privilegiado; nunca entra al actor.
- Penalizacion KL hacia el BC congelado, metida en la recompensa (estilo RLHF), mas fuerte en
  steer/accel/brake que en nitro/drift/fire/rescue (para dejarlos explorar).
- Recompensa descompuesta: progreso, tiempo, fuera de pista, vueltas, llegada y bonos pequenos de
  habilidades. Terminacion por atasco (3 s a < 1 m/s). Pistas de entrenamiento aleatorias por episodio.

Uso: python fusion/train_ppo.py --init fusion/weights/fusion_bc.pt --out fusion/weights/fusion_ppo.pt --hours 2.5
"""
import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import History, downsample, load_fusion  # noqa: E402
from stk_agent.config import RaceSettings  # noqa: E402
from stk_agent.dataset import DRIVING_PHASES  # noqa: E402
from stk_agent.env import TrainingEnv  # noqa: E402

DEFAULT_TRACKS = ["lighthouse", "abyss", "black_forest", "candela_city", "cornfield_crossing",
                  "gran_paradiso_island", "fortmagma", "sandtrack", "minigolf", "stk_enterprise",
                  "olivermath", "snowtuxpeak", "ravenbridge_mansion", "snowmountain", "volcano_island",
                  "zengarden", "xr591"]  # las dos ultimas ya tienen demostraciones humanas (datos de otros grupos)
NOOP = {"steer": 0.0, "acceleration": 0.0, "brake": False, "nitro": False, "drift": False, "fire": False,
        "rescue": False}


class Critic(nn.Module):
    """MLP 7 -> 64 -> 64 -> 1 sobre estado privilegiado escalado (solo entrenamiento)."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(7, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def kart_of(state, slot=0):
    return next(k for k in state["karts"] if k["id"] == slot)


def critic_features(k):
    v = [k["speed"] / 40.0, k["overall_distance"] / 1000.0, float(bool(k["is_on_road"])), k["position"] / 8.0,
         k["energy"] / 100.0, k["finished_laps"] / 3.0, float(bool(k["has_finished_race"]))]
    return np.clip(np.array(v, dtype=np.float32), -10, 10)


def reward_terms(k0, k1, act):
    """Recompensa descompuesta por paso de politica (2 ticks). Devuelve (total, dict de terminos)."""
    raw = float(k1["overall_distance"] - k0["overall_distance"])
    # overall_distance arranca en ~ -longitud_de_pista antes de la salida y salta a ~0 al empezar:
    # un salto asi no es progreso (por paso real el maximo es ~1.5 m).
    dd = 0.0 if abs(raw) > 20.0 else float(np.clip(raw, -4.0, 4.0))
    on_road = bool(k1["is_on_road"])
    t = {"progress": 0.1 * dd, "time": -0.005, "offroad": 0.0 if on_road else -0.02,
         "lap": 2.0 * (k1["finished_laps"] - k0["finished_laps"]), "finish": 0.0, "nitro": 0.0, "drift": 0.0,
         "item": 0.0}
    if k1["has_finished_race"] and not k0["has_finished_race"]:
        t["finish"] = 10.0 + float(8 - k1["position"])
    # Bonos de habilidad pequenos: solo cuentan si el efecto es real (energia consumida, ya en curva, item usado).
    if act["nitro"] and k1["energy"] < k0["energy"] - 1e-3 and k1["speed"] > 10 and on_road:
        t["nitro"] = 0.02
    if act["drift"] and abs(act["steer"]) > 0.4 and k1["speed"] > 10 and on_road:
        t["drift"] = 0.01
    if k1["powerup"]["num"] < k0["powerup"]["num"]:
        t["item"] = 0.5
    return sum(t.values()), t


def sample_action(net, out_act, deterministic=False):
    """out_act [7] (salida cruda del paso final) -> (z, b, steer, lp_steer, lp_main, lp_skill)."""
    mean = out_act[0]
    logits = net.act_logits(out_act)[1:]
    std = net.log_std.exp()
    z = mean if deterministic else mean + std * torch.randn_like(mean)
    b = (torch.sigmoid(logits) > 0.5).float() if deterministic else torch.bernoulli(torch.sigmoid(logits))
    return z, b, torch.tanh(z)


def log_probs(net, out_act, z, b):
    """out_act [B,7], z [B], b [B,6] -> lp_steer, lp_main (accel,brake), lp_skill (nitro,drift,fire,rescue), entropia."""
    mean, logits = out_act[:, 0], net.act_logits(out_act)[:, 1:]
    std = net.log_std.exp()
    lp_steer = (-0.5 * ((z - mean) / std) ** 2 - net.log_std - 0.5 * math.log(2 * math.pi)
                - torch.log(1 - torch.tanh(z) ** 2 + 1e-6))
    lpb = -F.binary_cross_entropy_with_logits(logits, b, reduction="none")
    p = torch.sigmoid(logits)
    ent = (net.log_std + 0.5 * math.log(2 * math.pi * math.e)).squeeze() + \
          (-(p * torch.log(p + 1e-8) + (1 - p) * torch.log(1 - p + 1e-8))).sum(1)
    return lp_steer, lpb[:, :2].sum(1), lpb[:, 2:].sum(1), ent


def to_action(steer, b):
    return {"steer": float(steer), "acceleration": float(b[0]), "brake": bool(b[1]), "nitro": bool(b[2]),
            "drift": bool(b[3]), "fire": bool(b[4]), "rescue": bool(b[5])}


class Runner:
    """Un simulador, pistas aleatorias, historial de cuadros y deteccion de atasco."""
    def __init__(self, settings, tracks, episode_seconds, seed):
        self.env = TrainingEnv(settings, None, True)
        self.tracks, self.rng = list(tracks), random.Random(seed)
        self.episode_seconds = episode_seconds
        self.hist = History()
        self.stats = []
        self.rgb = None
        self.state = None
        self.new_episode()

    def new_episode(self):
        while True:
            track = self.rng.choice(self.tracks)
            try:
                rgb, info = self.env.reset(seed=self.rng.randrange(2 ** 31 - 1),
                                           options={"track": track, "laps": 1})
                break
            except Exception as e:  # pista que falla al cargar: se descarta y se sigue
                print(f"[aviso] reset fallo en {track}: {e}", flush=True)
                if len(self.tracks) > 1:
                    self.tracks.remove(track)
        self.track, self.hist = track, History()
        self.ep = {"track": track, "return": 0.0, "steps": 0, "dist0": 0.0, "slow": 0, "moved": False,
                   "nitro_steps": 0, "drift_steps": 0, "item_uses": 0, "rescues": 0}
        state = info["privileged"]
        # READY/SET: la carrera no acepta control; se avanza con noop hasta GO.
        guard = 0
        while state["phase"] not in DRIVING_PHASES and guard < 2000:
            rgb, _, term, trunc, info = self.env.step(NOOP)
            state, guard = info["privileged"], guard + 1
        self.rgb, self.state = rgb, state
        self.ep["dist0"] = kart_of(state)["overall_distance"]

    def step(self, action):
        k0 = kart_of(self.state)
        rgb, _, term, trunc, info = self.env.step(action)
        self.state = info["privileged"]
        k1 = kart_of(self.state)
        r, terms = reward_terms(k0, k1, action)
        e = self.ep
        e["steps"] += 1
        if e["steps"] == 1:
            e["dist0"] = k1["overall_distance"]  # recien aqui la distancia ya esta en la escala correcta
        e["return"] += r
        e["nitro_steps"] += terms["nitro"] > 0
        e["drift_steps"] += terms["drift"] > 0
        e["item_uses"] += terms["item"] > 0
        e["rescues"] += bool(action["rescue"])
        e["moved"] = e["moved"] or k1["speed"] > 3.0
        e["slow"] = e["slow"] + 1 if k1["speed"] < 1.0 else 0
        stuck = e["moved"] and e["slow"] >= 90 or (e["steps"] > 300 and not e["moved"])  # 3 s detenido
        if stuck:
            r -= 3.0
        self.rgb = rgb
        return rgb, r, bool(term or stuck), bool(trunc), stuck

    def finish_episode(self, stuck, finished):
        e = self.ep
        e["distance"] = kart_of(self.state)["overall_distance"] - e["dist0"]
        e["stuck"], e["finished"] = bool(stuck), bool(finished)
        self.stats.append(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="checkpoint BC de fusion/train_bc.py")
    ap.add_argument("--out", default="fusion/weights/fusion_ppo.pt")
    ap.add_argument("--config", default="configs/evaluation.json")
    ap.add_argument("--tracks", nargs="+", default=DEFAULT_TRACKS)
    ap.add_argument("--hours", type=float, default=2.5)
    ap.add_argument("--rollout", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=64)
    ap.add_argument("--lr-enc", type=float, default=3e-6)
    ap.add_argument("--lr-head", type=float, default=2e-5)
    ap.add_argument("--target-kl", type=float, default=0.05, help="corte anticipado de la actualizacion")
    ap.add_argument("--lr-critic", type=float, default=1e-3)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=0.001)
    ap.add_argument("--kl-main", type=float, default=0.02, help="beta KL en steer/accel/brake")
    ap.add_argument("--kl-skill", type=float, default=0.002, help="beta KL en nitro/drift/fire/rescue")
    ap.add_argument("--episode-seconds", type=float, default=100.0)
    ap.add_argument("--max-iters", type=int, default=100000)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = load_fusion(args.init, dev)
    ref = copy.deepcopy(net).eval()
    ref.gru.flatten_parameters()  # deepcopy deja los pesos de la GRU fragmentados para cuDNN
    for p in ref.parameters():
        p.requires_grad_(False)
    critic = Critic().to(dev)
    # BN con estadisticas fijas y sin dropout (rollouts y actualizacion coherentes). La GRU de cuDNN
    # no admite backward en eval(), por eso el modelo queda en train() y solo BN/Dropout en eval().
    net.train()
    for m in net.modules():
        if isinstance(m, (nn.BatchNorm2d, nn.Dropout)):
            m.eval()
    enc_ids = {id(p) for p in net.features.parameters()}
    head = [p for p in net.parameters() if id(p) not in enc_ids]
    opt = torch.optim.Adam([{"params": net.features.parameters(), "lr": args.lr_enc},
                            {"params": head, "lr": args.lr_head},
                            {"params": critic.parameters(), "lr": args.lr_critic}])
    state_path = Path(str(args.out) + ".state")
    it0, elapsed0 = 0, 0.0
    if args.resume and state_path.exists():
        st = torch.load(state_path, map_location=dev, weights_only=False)
        net.load_state_dict(st["actor"]); critic.load_state_dict(st["critic"]); opt.load_state_dict(st["opt"])
        it0, elapsed0 = st["iter"], st["elapsed"]
        print(f"reanudado en iteracion {it0} ({elapsed0 / 3600:.2f} h previas)", flush=True)

    settings = RaceSettings.load(args.config).updated(max_seconds=args.episode_seconds, laps=1)
    runner = Runner(settings, args.tracks, args.episode_seconds, args.seed + it0)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    t_start, budget = time.time(), args.hours * 3600 - elapsed0
    ra = args.rollout

    for it in range(it0, args.max_iters):
        if time.time() - t_start > budget:
            break
        # ---------------- rollout ----------------
        W = torch.zeros((ra, 9, 72, 128, 3), dtype=torch.uint8, device=dev)
        Z = torch.zeros(ra, device=dev); B = torch.zeros(ra, 6, device=dev)
        LPold = torch.zeros(ra, device=dev); R = torch.zeros(ra, device=dev); D = torch.zeros(ra, device=dev)
        V = torch.zeros(ra, device=dev); CF = torch.zeros(ra, 7, device=dev)
        t0 = time.time()
        for t in range(ra):
            small = downsample(runner.rgb)
            runner.hist.add(small)
            w = torch.from_numpy(runner.hist.window()).to(dev)
            W[t] = w
            CF[t] = torch.from_numpy(critic_features(kart_of(runner.state))).to(dev)
            with torch.no_grad():
                out = net(w[None])["act"][:, -1].float()
                z, b, steer = sample_action(net, out[0])
                lps, lpm, lpk, _ = log_probs(net, out, z[None], b[None])
                outr = ref(w[None])["act"][:, -1].float()
                rs, rm, rk, _ = log_probs(ref, outr, z[None], b[None])
                V[t] = critic(CF[t][None])[0]
            Z[t], B[t] = z, b
            LPold[t] = (lps + lpm + lpk)[0]
            action = to_action(steer, b)
            _, r, term, trunc, stuck = runner.step(action)
            # KL hacia el BC dentro de la recompensa (estimador por muestra)
            r -= args.kl_main * float((lps + lpm - rs - rm)[0]) + args.kl_skill * float((lpk - rk)[0])
            if trunc and not term:  # limite de tiempo: bootstrap con el valor del estado final
                with torch.no_grad():
                    r += args.gamma * float(critic(torch.from_numpy(critic_features(kart_of(runner.state))).to(dev)[None])[0])
            R[t], D[t] = r, float(term or trunc)
            if term or trunc:
                runner.finish_episode(stuck, bool(kart_of(runner.state)["has_finished_race"]))
                runner.new_episode()
        with torch.no_grad():
            last_v = critic(torch.from_numpy(critic_features(kart_of(runner.state))).to(dev)[None])[0]
        # ---------------- GAE ----------------
        adv = torch.zeros(ra, device=dev)
        gae = 0.0
        for t in reversed(range(ra)):
            nv = last_v if t == ra - 1 else V[t + 1]
            delta = R[t] + args.gamma * nv * (1 - D[t]) - V[t]
            gae = delta + args.gamma * args.lam * (1 - D[t]) * gae
            adv[t] = gae
        ret = adv + V
        adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
        # ---------------- actualizacion ----------------
        stop = False
        for ep_i in range(args.epochs):
            perm = torch.randperm(ra, device=dev)
            for i in range(0, ra, args.minibatch):
                mb = perm[i:i + args.minibatch]
                out = net(W[mb])["act"][:, -1].float()
                lps, lpm, lpk, ent = log_probs(net, out, Z[mb], B[mb])
                logr = lps + lpm + lpk - LPold[mb]
                ratio = logr.exp()
                pg = -torch.min(ratio * adv_n[mb], ratio.clamp(1 - args.clip, 1 + args.clip) * adv_n[mb]).mean()
                vloss = F.mse_loss(critic(CF[mb]), ret[mb])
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
        # ---------------- registro ----------------
        eps, runner.stats = runner.stats, []
        msg = (f"iter {it + 1:4d} | {ra / (time.time() - t0):.1f} pasos/s | R/paso={R.mean().item():.4f} "
               f"V~{V.mean().item():.2f} kl={approx_kl:.4f} std={net.log_std.exp().item():.3f} | episodios={len(eps)}")
        if eps:
            msg += (f" ret={np.mean([e['return'] for e in eps]):.1f} dist={np.mean([e['distance'] for e in eps]):.0f}m "
                    f"atasco={sum(e['stuck'] for e in eps)} fin={sum(e['finished'] for e in eps)} "
                    f"nitro={sum(e['nitro_steps'] for e in eps)} drift={sum(e['drift_steps'] for e in eps)} "
                    f"items={sum(e['item_uses'] for e in eps)} rescue={sum(e['rescues'] for e in eps)}")
        print(msg, flush=True)
        torch.save({"model": net.state_dict(), "epoch": it + 1, "horizon": net.horizon, "L": 8}, args.out)
        torch.save({"actor": net.state_dict(), "critic": critic.state_dict(), "opt": opt.state_dict(),
                    "iter": it + 1, "elapsed": elapsed0 + time.time() - t_start}, state_path)
    print("PPO terminado:", args.out, flush=True)
    runner.env.close()


if __name__ == "__main__":
    main()
