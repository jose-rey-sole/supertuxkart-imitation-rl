"""Preentrenamiento auto-supervisado del encoder de DrivingNet (sin etiquetas de tarea).

Dos senales sobre pares (cuadro t, cuadro t+K) del mismo episodio:
  - ATC: InfoNCE entre el embedding del cuadro t (encoder online + predictor) y el de t+K
    (encoder EMA), con el resto del batch como negativos.
  - Dinamica inversa: predecir la accion tomada en t a partir de (z_t, z_{t+K}). Obliga al
    encoder a codificar lo que el control cambia (movimiento, giro), no solo apariencia.

Uso: python imitation/train_ssl.py --data imitation/dataset_main.npz --hours 2.5
"""
import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from dataset_io import fetch, load_dataset  # noqa: E402
from policy import DrivingNet, to_input  # noqa: E402
from train_imitation import prev_index, random_shift_pair  # noqa: E402

FEAT = 256 * 5 * 8


def make_view(frames, prev_idx, idx, pad):
    """Vista aumentada (random-shift identico en cur y prev + brillo) -> entrada [B,6,H,W]."""
    dev = prev_idx.device
    cur, prev = fetch(frames, idx, dev).float(), fetch(frames, prev_idx[idx], dev).float()
    cur, prev = random_shift_pair(cur, prev, pad)
    b = cur.shape[0]
    gain = 0.75 + 0.5 * torch.rand(b, 1, 1, 1, device=cur.device)
    bias = (torch.rand(b, 1, 1, 1, device=cur.device) - 0.5) * 40
    cur = (cur * gain + bias).clamp(0, 255).to(torch.uint8)
    prev = (prev * gain + bias).clamp(0, 255).to(torch.uint8)
    return to_input(cur, prev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["imitation/dataset_main.npz"])
    ap.add_argument("--out", default="imitation/weights/ssl_encoder.pt")
    ap.add_argument("--hours", type=float, default=2.5, help="limite de tiempo de reloj")
    ap.add_argument("--max-epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--k", type=int, default=3, help="separacion (en cuadros del dataset) entre ancla y positivo")
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--ema", type=float, default=0.99)
    ap.add_argument("--inv-weight", type=float, default=1.0, help="peso de la perdida de dinamica inversa")
    ap.add_argument("--shift-pad", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = load_dataset(args.data)
    episode = np.asarray(d["episode"])
    frames = d["frames"]  # numpy (memmap si el dataset es una carpeta): se lee por lote con fetch()
    actions = torch.from_numpy(np.asarray(d["actions"])).to(dev)
    prev_idx = torch.from_numpy(prev_index(episode)).to(dev)

    # Anclas validas: existe t+K dentro del mismo episodio.
    n = len(episode)
    valid = np.where(np.arange(n) + args.k < n)[0]
    valid = valid[episode[valid] == episode[valid + args.k]]
    valid = torch.from_numpy(valid).to(dev)
    print(f"device={dev} frames={n} anclas={len(valid)} episodios={len(np.unique(episode))}", flush=True)

    out_dim = actions.shape[1]
    pos = actions[:, 1:].float().mean(0)
    pos_weight = ((1 - pos) / pos.clamp_min(1e-3)).clamp(0.1, 15.0)
    pos_weight[0] = 1.0

    enc = DrivingNet(out_dim).features.to(dev)
    proj = nn.Sequential(nn.Flatten(), nn.Linear(FEAT, 512), nn.ReLU(inplace=True), nn.Linear(512, 128)).to(dev)
    pred = nn.Sequential(nn.Linear(128, 128), nn.ReLU(inplace=True), nn.Linear(128, 128)).to(dev)
    inv = nn.Sequential(nn.Linear(2 * FEAT, 256), nn.ReLU(inplace=True), nn.Linear(256, out_dim)).to(dev)
    enc_t, proj_t = copy.deepcopy(enc), copy.deepcopy(proj)
    for p in list(enc_t.parameters()) + list(proj_t.parameters()):
        p.requires_grad_(False)

    params = list(enc.parameters()) + list(proj.parameters()) + list(pred.parameters()) + list(inv.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-2)
    steps_per_epoch = len(valid) // args.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.max_epochs * steps_per_epoch,
                                                pct_start=0.05)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + args.hours * 3600
    best, stop = float("inf"), False
    for epoch in range(args.max_epochs):
        enc.train(); enc_t.train()
        perm = valid[torch.randperm(len(valid), device=dev)]
        t0, tot = time.time(), np.zeros(4)
        for s in range(steps_per_epoch):
            a = perm[s * args.batch:(s + 1) * args.batch]
            p = a + args.k
            xa = make_view(frames, prev_idx, a, args.shift_pad)
            xp = make_view(frames, prev_idx, p, args.shift_pad)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                fa, fp = enc(xa).flatten(1), enc(xp).flatten(1)
                q = F.normalize(pred(proj(fa)).float(), dim=1)
                with torch.no_grad():
                    k = F.normalize(proj_t(enc_t(xp)).float(), dim=1)
                logits = q @ k.T / args.tau
                l_nce = F.cross_entropy(logits, torch.arange(len(a), device=dev))
                o = inv(torch.cat([fa, fp], dim=1)).float()
            y = actions[a]
            l_steer = F.smooth_l1_loss(o[:, 0], y[:, 0], beta=0.2)
            l_bin = F.binary_cross_entropy_with_logits(o[:, 1:], y[:, 1:], pos_weight=pos_weight)
            loss = l_nce + args.inv_weight * (5.0 * l_steer + l_bin)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            sched.step()
            with torch.no_grad():  # EMA del encoder objetivo
                for src, dst in ((enc, enc_t), (proj, proj_t)):
                    for ps, pd in zip(src.parameters(), dst.parameters()):
                        pd.mul_(args.ema).add_(ps.detach(), alpha=1 - args.ema)
            acc = (logits.argmax(1) == torch.arange(len(a), device=dev)).float().mean().item()
            tot += [loss.item(), l_nce.item(), (5.0 * l_steer + l_bin).item(), acc]
            if time.time() > deadline:
                stop = True
                steps_done = s + 1
                break
        else:
            steps_done = steps_per_epoch
        tot /= steps_done
        print(f"epoch {epoch + 1:3d} loss={tot[0]:.4f} nce={tot[1]:.4f} inv={tot[2]:.4f} "
              f"nce_acc={tot[3]:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if tot[0] < best:
            best = tot[0]
        # Se guarda cada epoca (el ultimo es el util: el schedule OneCycle termina en lr bajo).
        torch.save({"features": enc.state_dict(), "epoch": epoch + 1, "loss": float(tot[0]), "k": args.k}, args.out)
        if stop:
            print("limite de tiempo alcanzado", flush=True)
            break
    print("encoder SSL:", args.out)


if __name__ == "__main__":
    main()
