"""Behavior cloning: entrena DrivingNet con los frames/acciones de build_dataset.py.

Uso: python imitation/train_imitation.py --epochs 30 --val-last 1
     python imitation/train_imitation.py --epochs 30 --val-last 0   # modelo final con todos los datos
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from policy import DrivingNet, to_input  # noqa: E402


def prev_index(episode: np.ndarray) -> np.ndarray:
    idx = np.arange(len(episode))
    prev = idx - 1
    prev[0] = 0
    same = episode[prev] == episode
    return np.where(same, prev, idx)


def random_shift_pair(cur, prev, pad):
    """cur/prev: [N,H,W,C] float, mismo dispositivo. Recorte aleatorio tipo DrQ-v2 (pad +
    crop) con el MISMO desplazamiento para cur y prev: si se movieran distinto se inventaria
    un movimiento relativo falso, justo la senal de velocidad que el modelo necesita de verdad."""
    n, h, w, c = cur.shape
    cur_p = F.pad(cur.permute(0, 3, 1, 2), (pad,) * 4, mode="replicate")
    prev_p = F.pad(prev.permute(0, 3, 1, 2), (pad,) * 4, mode="replicate")
    oy = torch.randint(0, 2 * pad + 1, (n,), device=cur.device)
    ox = torch.randint(0, 2 * pad + 1, (n,), device=cur.device)
    rows = (oy.view(n, 1, 1, 1) + torch.arange(h, device=cur.device).view(1, 1, h, 1)).expand(n, c, h, w)
    cols = (ox.view(n, 1, 1, 1) + torch.arange(w, device=cur.device).view(1, 1, 1, w)).expand(n, c, h, w)
    bidx = torch.arange(n, device=cur.device).view(n, 1, 1, 1).expand(n, c, h, w)
    cidx = torch.arange(c, device=cur.device).view(1, c, 1, 1).expand(n, c, h, w)
    cur_s = cur_p[bidx, cidx, rows, cols].permute(0, 2, 3, 1)
    prev_s = prev_p[bidx, cidx, rows, cols].permute(0, 2, 3, 1)
    return cur_s, prev_s


def augment(cur, prev, steer, drift, flip, shift_pad=4):
    """cur/prev uint8 [B,H,W,3] en GPU. Devuelve (cur, prev, steer, drift) aumentados."""
    b = cur.shape[0]
    cur, prev = cur.float(), prev.float()
    if shift_pad > 0:
        cur, prev = random_shift_pair(cur, prev, shift_pad)
    if flip:
        m = torch.rand(b, device=cur.device) < 0.5
        cur = torch.where(m[:, None, None, None], cur.flip(2), cur)
        prev = torch.where(m[:, None, None, None], prev.flip(2), prev)
        steer = torch.where(m, -steer, steer)
    gain = (0.75 + 0.5 * torch.rand(b, 1, 1, 1, device=cur.device))
    bias = (torch.rand(b, 1, 1, 1, device=cur.device) - 0.5) * 40
    cur = (cur * gain + bias).clamp(0, 255).to(torch.uint8)
    prev = (prev * gain + bias).clamp(0, 255).to(torch.uint8)
    return cur, prev, steer, drift


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["imitation/dataset.npz"],
                     help="uno o varios .npz (se concatenan)")
    ap.add_argument("--out", default="imitation/weights/model.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-last", type=int, default=1, help="ultimos N episodios como validacion (0 = entrenar con todo)")
    ap.add_argument("--no-flip", action="store_true")
    ap.add_argument("--shift-pad", type=int, default=4,
                     help="pixeles de recorte aleatorio tipo DrQ (random-shift); 0 lo desactiva")
    ap.add_argument("--init-encoder", default=None, help="checkpoint de train_ssl.py para inicializar el encoder")
    ap.add_argument("--encoder-lr-mult", type=float, default=0.3,
                     help="multiplicador de lr del encoder preentrenado respecto a la cabeza")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pos-weight-cap", type=float, default=15.0,
                     help="limite del peso extra para clases binarias raras (brake/nitro/drift/fire)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parts = [np.load(p) for p in args.data]
    # Varios .npz (p. ej. principal + recuperacion): los ids de episodio se desplazan para no chocar.
    offsets = np.cumsum([0] + [int(p["episode"].max()) + 1 for p in parts[:-1]])
    episode = np.concatenate([p["episode"] + o for p, o in zip(parts, offsets)])
    prev_idx = torch.from_numpy(prev_index(episode)).to(dev)
    frames = torch.from_numpy(np.concatenate([p["frames"] for p in parts])).to(dev)
    actions = torch.from_numpy(np.concatenate([p["actions"] for p in parts])).to(dev)
    weights = torch.from_numpy(np.concatenate([
        p["weights"] if "weights" in p.files else np.ones(len(p["frames"]), np.float32)  # dataset viejo sin pesos de atasco
        for p in parts])).to(dev)

    ids = np.unique(episode)
    val_ids = ids[len(ids) - args.val_last:] if args.val_last > 0 else np.array([], dtype=ids.dtype)
    val_mask = np.isin(episode, val_ids)
    tr = torch.from_numpy(np.where(~val_mask)[0]).to(dev)
    va = torch.from_numpy(np.where(val_mask)[0]).to(dev)
    print(f"device={dev} train={len(tr)} val={len(va)} episodios={len(ids)} val_ids={val_ids.tolist()}")

    # Acciones binarias raras (freno, nitro, derrape, disparo) quedan ahogadas en la BCE
    # porque el humano casi no las usa: sin pesarlas, el modelo aprende a no usarlas nunca.
    # 'acelerar' NO entra en esto: es mayoria porque casi siempre hay que acelerar, no porque
    # el humano la use poco por error; bajarle el peso solo le enseña a dudar de acelerar.
    pos = actions[tr, 1:].float().mean(0)
    pos_weight = ((1 - pos) / pos.clamp_min(1e-3)).clamp(0.1, args.pos_weight_cap)
    pos_weight[0] = 1.0
    print("pos_weight (accel,brake,nitro,drift,fire):", pos_weight.round(decimals=2).tolist())

    model = DrivingNet(actions.shape[1]).to(dev)
    enc_lr = args.lr
    if args.init_encoder:
        ssl = torch.load(args.init_encoder, map_location=dev, weights_only=False)
        model.features.load_state_dict(ssl["features"])
        enc_lr = args.lr * args.encoder_lr_mult
        print(f"encoder SSL cargado de {args.init_encoder} (epoca {ssl['epoch']}), lr encoder={enc_lr:g}")
    groups = [{"params": model.features.parameters(), "lr": enc_lr}, {"params": model.head.parameters(), "lr": args.lr}]
    opt = torch.optim.AdamW(groups, weight_decay=1e-2)
    steps = args.epochs * (len(tr) // args.batch + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[enc_lr, args.lr], total_steps=steps, pct_start=0.15)

    def loss_fn(out, y, w):
        l_steer = F.smooth_l1_loss(torch.tanh(out[:, 0]), y[:, 0], beta=0.2, reduction="none")
        l_bin = F.binary_cross_entropy_with_logits(out[:, 1:], y[:, 1:], pos_weight=pos_weight, reduction="none").mean(dim=1)
        l_steer = (l_steer * w).mean()
        l_bin = (l_bin * w).mean()
        return 5.0 * l_steer + l_bin, l_steer

    @torch.no_grad()
    def evaluate():
        model.eval()
        errs, hits = [], []
        for i in range(0, len(va), 256):
            b = va[i:i + 256]
            x = to_input(frames[b], frames[prev_idx[b]])
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                out = model(x).float()
            y = actions[b]
            errs.append((torch.tanh(out[:, 0]) - y[:, 0]).abs())
            hits.append(((out[:, 1:] > 0).float() == (y[:, 1:] > 0.5).float()).float())
        return torch.cat(errs).mean().item(), torch.cat(hits).mean(0).cpu().numpy()

    best = float("inf")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        model.train()
        perm = tr[torch.randperm(len(tr), device=dev)]
        t0, total, n = time.time(), 0.0, 0
        for i in range(0, len(perm), args.batch):
            b = perm[i:i + args.batch]
            y = actions[b].clone()
            cur, prev, steer, drift = augment(frames[b], frames[prev_idx[b]], y[:, 0], y[:, 4],
                                              not args.no_flip, args.shift_pad)
            y[:, 0] = steer
            x = to_input(cur, prev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                out = model(x).float()
            loss, _ = loss_fn(out, y, weights[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            total += loss.item() * len(b)
            n += len(b)
        msg = f"epoch {epoch + 1:3d}/{args.epochs} loss={total / n:.4f} ({time.time() - t0:.1f}s)"
        if len(va):
            mae, acc = evaluate()
            msg += f" | val steer_MAE={mae:.4f} acc(accel,brake,nitro,drift,fire)={np.round(acc, 3)}"
            # steer_MAE solo no alcanza para elegir el checkpoint: una epoca puede girar bien
            # y casi no acelerar (kart quieto) y aun asi tener el mejor MAE de giro. Se penaliza
            # cualquier precision baja (sobre todo acelerar, acc[0]) para no guardar ese caso.
            score = mae + max(0.0, 0.9 - float(acc[0])) + 0.1 * (1.0 - float(acc.mean()))
        else:
            score = -epoch  # sin validacion: guarda siempre el ultimo
        if score < best:
            best = score
            torch.save({"model": model.state_dict(), "epoch": epoch + 1, "val_steer_mae": mae if len(va) else None,
                        "out_dim": actions.shape[1]}, args.out)
            msg += "  *"
        print(msg)
    print("checkpoint:", args.out)


if __name__ == "__main__":
    main()
