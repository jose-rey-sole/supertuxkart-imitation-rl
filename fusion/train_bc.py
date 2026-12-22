"""BC de MarioCar-F sobre ventanas de L pasos, con acciones futuras y cabezas auxiliares.

Uso: python fusion/train_bc.py --data imitation/dataset_main.npz --init-encoder imitation/weights/ssl_encoder.pt
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import HORIZON, L, FusionNet, load_compatible  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "imitation"))
from dataset_io import fetch, load_dataset  # noqa: E402
from train_imitation import prev_index  # noqa: E402


def next_index(episode):
    idx = np.arange(len(episode))
    nxt = np.minimum(idx + 1, len(episode) - 1)
    return np.where(episode[nxt] == episode, nxt, idx)


def chain(index, start, steps):
    """start [B] -> [B, steps+1] aplicando 'index' sucesivamente (columna 0 = start)."""
    cols = [start]
    for _ in range(steps):
        cols.append(index[cols[-1]])
    return torch.stack(cols, dim=1)


def random_shift(x, pad):
    """x [N,H,W,C] float: mismo recorte aleatorio (pad+crop tipo DrQ) en todos los canales."""
    n, h, w, c = x.shape
    xp = F.pad(x.permute(0, 3, 1, 2), (pad,) * 4, mode="replicate")
    oy = torch.randint(0, 2 * pad + 1, (n,), device=x.device)
    ox = torch.randint(0, 2 * pad + 1, (n,), device=x.device)
    rows = (oy.view(n, 1, 1, 1) + torch.arange(h, device=x.device).view(1, 1, h, 1)).expand(n, c, h, w)
    cols = (ox.view(n, 1, 1, 1) + torch.arange(w, device=x.device).view(1, 1, 1, w)).expand(n, c, h, w)
    b = torch.arange(n, device=x.device).view(n, 1, 1, 1).expand(n, c, h, w)
    ch = torch.arange(c, device=x.device).view(1, c, 1, 1).expand(n, c, h, w)
    return xp[b, ch, rows, cols].permute(0, 2, 3, 1)


def augment(win, steer_flip_mask, pad):
    """win uint8 [B,T1,H,W,3]. Mismo shift/brillo/flip en toda la ventana (coherencia temporal)."""
    b, t1, h, w, _ = win.shape
    x = win.float().permute(0, 2, 3, 1, 4).reshape(b, h, w, t1 * 3)
    if pad > 0:
        x = random_shift(x, pad)
    x = torch.where(steer_flip_mask[:, None, None, None], x.flip(2), x)
    gain = 0.75 + 0.5 * torch.rand(b, 1, 1, 1, device=x.device)
    bias = (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 40
    x = (x * gain + bias).clamp(0, 255).to(torch.uint8)
    return x.reshape(b, h, w, t1, 3).permute(0, 3, 1, 2, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["imitation/dataset_main.npz"])
    ap.add_argument("--out", default="fusion/weights/fusion_bc.pt")
    ap.add_argument("--arch", default="base", choices=["base", "mid", "large"], help="encoder: base (SSL) | mid | large (residuales, sin SSL)")
    ap.add_argument("--hid", type=int, default=256, help="ancho de la GRU")
    ap.add_argument("--init-encoder", default=None)
    ap.add_argument("--init-model", default=None, help="checkpoint de fusion (.pt) del que continuar (afinado, p. ej. tras DAgger)")
    ap.add_argument("--encoder-lr-mult", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--frac", type=float, default=0.5, help="fraccion de ventanas de entrenamiento por epoca")
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-last", type=int, default=3)
    ap.add_argument("--shift-pad", type=int, default=4)
    ap.add_argument("--pos-weight-cap", type=float, default=15.0)
    ap.add_argument("--future-weight", type=float, default=0.5)
    ap.add_argument("--aux-weight", type=float, default=0.3)
    ap.add_argument("--geo-weight", type=float, default=1.0, help="peso de la cabeza de geometria (lat, rumbo, curvatura); solo cuadros con etiqueta")
    ap.add_argument("--hours", type=float, default=2.0, help="tope de tiempo de reloj")
    ap.add_argument("--keep-epochs", action="store_true", help="ademas guarda una copia por epoca (<out>.epN) para evaluar a mitad de camino")
    ap.add_argument("--save-last", action="store_true", help="guarda SIEMPRE la ultima epoca (la validacion humana es ruidosa y no representa la conduccion propia)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-weight", type=float, default=0.0,
                    help="tope del peso por cuadro (0 = sin tope, comportamiento historico). El 'stall' de build_dataset/"
                         "collect_teacher no esta acotado con velocidad negativa (pesos hasta ~2000; ver reports/code_review.md)")
    ap.add_argument("--geo-fix", action="store_true",
                    help="geo: estandariza cada dimension por su sd de entrenamiento y niega los 4 objetivos al espejar la imagen "
                         "(el flip historico solo negaba el volante)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = load_dataset(args.data)
    if "aux" not in d:
        raise SystemExit("El dataset no tiene 'aux' (velocidad/en pista): reconstruyelo con build_dataset.py actual.")
    episode = np.asarray(d["episode"])
    frames = d["frames"]  # numpy (memmap si el dataset es una carpeta): se lee por lote con fetch()
    actions = torch.from_numpy(np.asarray(d["actions"])).to(dev)
    weights = torch.from_numpy(np.asarray(d["weights"])).to(dev)
    if args.max_weight > 0:
        w0 = weights
        weights = weights.clamp(max=args.max_weight)
        ess = lambda w: float(w.sum() ** 2 / (w.double() ** 2).sum() / len(w))
        print(f"--max-weight {args.max_weight:g}: peso medio {float(w0.mean()):.2f} -> {float(weights.mean()):.2f}, "
              f"ESS/N {ess(w0):.3f} -> {ess(weights):.3f}, {float((w0 > args.max_weight).float().mean()):.1%} de cuadros recortados", flush=True)
    aux =torch.from_numpy(np.asarray(d["aux"])).to(dev)
    geo = torch.from_numpy(np.asarray(d["geo"])).to(dev)   # NaN donde no hay etiqueta (datos humanos)
    print(f"etiquetas de geometria: {float((~torch.isnan(geo[:, 0])).float().mean()):.1%} de los cuadros", flush=True)
    geo_sd = torch.ones(geo.shape[1], device=dev)
    if args.geo_fix:
        lab = geo[~torch.isnan(geo[:, 0])]
        geo_sd = lab.std(0).clamp_min(1e-3)
        print("geo-fix: sd por dimension (lat/5, rumbo, k20*4, k40*4):", [round(float(v), 3) for v in geo_sd], flush=True)
    prev_idx = torch.from_numpy(prev_index(episode)).to(dev)
    next_idx = torch.from_numpy(next_index(episode)).to(dev)

    ids = np.unique(episode)
    val_ids = ids[len(ids) - args.val_last:] if args.val_last > 0 else np.array([], dtype=ids.dtype)
    val_mask = np.isin(episode, val_ids)
    tr = torch.from_numpy(np.where(~val_mask)[0]).to(dev)
    va = torch.from_numpy(np.where(val_mask)[0]).to(dev)
    print(f"device={dev} train={len(tr)} val={len(va)} episodios={len(ids)} val_ids={val_ids.tolist()}", flush=True)

    pos = actions[tr, 1:].float().mean(0)
    pos_weight = ((1 - pos) / pos.clamp_min(1e-3)).clamp(0.1, args.pos_weight_cap)
    pos_weight[0] = 1.0
    print("pos_weight (accel,brake,nitro,drift,fire,rescue):", pos_weight.round(decimals=2).tolist(), flush=True)

    net = FusionNet(hid=args.hid, arch=args.arch).to(dev)
    enc_lr = args.lr
    if args.init_encoder:
        ssl = torch.load(args.init_encoder, map_location=dev, weights_only=False)
        net.features.load_state_dict(ssl["features"])
        enc_lr = args.lr * args.encoder_lr_mult
        print(f"encoder SSL cargado (epoca {ssl['epoch']}), lr encoder={enc_lr:g}", flush=True)
    if args.init_model:
        ck = torch.load(args.init_model, map_location=dev, weights_only=False)
        load_compatible(net, ck["model"])
        print(f"modelo inicial cargado de {args.init_model} (epoca {ck.get('epoch')})", flush=True)
    enc_ids = {id(p) for p in net.features.parameters()}
    rest = [p for p in net.parameters() if id(p) not in enc_ids and p is not net.log_std]
    opt = torch.optim.AdamW([{"params": net.features.parameters(), "lr": enc_lr},
                             {"params": rest, "lr": args.lr}], weight_decay=1e-2)
    per_epoch = int(len(tr) * args.frac) // args.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[enc_lr, args.lr], total_steps=args.epochs * per_epoch,
                                                pct_start=0.15)

    def targets(fidx):
        """fidx [B,T] -> dict de etiquetas por paso."""
        y = actions[fidx]                                   # [B,T,7]
        fut_idx = [fidx]
        valid = []
        for _ in range(HORIZON):
            nxt = next_idx[fut_idx[-1]]
            valid.append(nxt != fut_idx[-1])
            fut_idx.append(nxt)
        fy = torch.stack([actions[i][..., :2] for i in fut_idx[1:]], dim=2)  # [B,T,H,2] steer, accel
        fv = torch.stack(valid, dim=2).float()                               # [B,T,H]
        return y, fy, fv, aux[fidx], geo[fidx]

    def loss_fn(out, y, fy, fv, ax, gx, w):
        o = out["act"].float()
        l_steer = F.smooth_l1_loss(torch.tanh(o[..., 0]), y[..., 0], beta=0.2, reduction="none")
        l_bin = F.binary_cross_entropy_with_logits(o[..., 1:], y[..., 1:], pos_weight=pos_weight,
                                                   reduction="none").mean(-1)
        fo = out["future"].float().reshape(*o.shape[:2], HORIZON, 2)
        l_fs = (F.smooth_l1_loss(torch.tanh(fo[..., 0]), fy[..., 0], beta=0.2, reduction="none") * fv).mean(-1)
        l_fa = (F.binary_cross_entropy_with_logits(fo[..., 1], fy[..., 1], reduction="none") * fv).mean(-1)
        a = out["aux"].float()
        l_sp = F.smooth_l1_loss(a[..., 0], ax[..., 0] / 30.0, reduction="none")
        l_rd = F.binary_cross_entropy_with_logits(a[..., 1], ax[..., 1], reduction="none")
        gm = (~torch.isnan(gx[..., 0])).float()
        l_geo = (F.smooth_l1_loss(out["geo"].float(), torch.nan_to_num(gx) / geo_sd, reduction="none").mean(-1)) * gm
        per = (5.0 * l_steer + l_bin + args.future_weight * (5.0 * l_fs + l_fa) + args.aux_weight * (l_sp + l_rd)
               + args.geo_weight * l_geo)
        return (per * w).mean(), l_steer.mean()

    @torch.no_grad()
    def evaluate():
        net.eval()
        errs, hits, pred_rate, true_rate = [], [], [], []
        step = max(1, len(va) // 6000)
        sel = va[::step]
        for i in range(0, len(sel), 128):
            e = sel[i:i + 128]
            win = chain(prev_idx, e, L).flip(1)               # [B,L+1] antiguo -> reciente
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                out = net(fetch(frames, win, dev))["act"][:, -1].float()
            logit_cal = out[:, 1:] - torch.log(pos_weight)    # prior corregido igual que se guarda en el modelo
            y = actions[e]
            errs.append((torch.tanh(out[:, 0]) - y[:, 0]).abs())
            hits.append(((logit_cal > 0).float() == (y[:, 1:] > 0.5).float()).float())
            pred_rate.append((logit_cal > 0).float())
            true_rate.append((y[:, 1:] > 0.5).float())
        net.train()
        cat = lambda v: torch.cat(v).mean(0).cpu().numpy()
        return torch.cat(errs).mean().item(), cat(hits), cat(pred_rate), cat(true_rate)

    best, deadline = float("inf"), time.time() + args.hours * 3600
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    net.train()
    for epoch in range(args.epochs):
        t0, total, n = time.time(), 0.0, 0
        perm = tr[torch.randperm(len(tr), device=dev)[:per_epoch * args.batch]]
        for i in range(per_epoch):
            e = perm[i * args.batch:(i + 1) * args.batch]
            win = chain(prev_idx, e, L).flip(1)               # [B,L+1]
            fidx = win[:, 1:]
            y, fy, fv, ax, gx = targets(fidx)
            flip = torch.rand(len(e), device=dev) < 0.5
            y, fy = y.clone(), fy.clone()
            y[..., 0] = torch.where(flip[:, None], -y[..., 0], y[..., 0])
            fy[..., 0] = torch.where(flip[:, None, None], -fy[..., 0], fy[..., 0])
            if args.geo_fix:   # al espejar la imagen cambian de signo lat, rumbo y curvaturas (NaN se conserva)
                gx = torch.where(flip[:, None, None], -gx, gx)
            x =augment(fetch(frames, win, dev), flip, args.shift_pad)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                out = net(x)
            loss, _ = loss_fn(out, y, fy, fv, ax, gx, weights[fidx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
            total += loss.item() * len(e)
            n += len(e)
        msg = f"epoch {epoch + 1:3d}/{args.epochs} loss={total / n:.4f} ({time.time() - t0:.0f}s)"
        score = -epoch
        if len(va):
            mae, acc, pr, tr_rate = evaluate()
            msg += (f" | val steer_MAE={mae:.4f} acc={np.round(acc, 3)}"
                    f" | tasa pred/real (brake,nitro,drift,fire)={np.round(pr[1:5], 3)}/{np.round(tr_rate[1:5], 3)}")
            score = mae + max(0.0, 0.9 - float(acc[0])) + 0.1 * (1.0 - float(acc.mean()))
        if args.save_last or score < best:
            best = score
            bias = torch.zeros_like(net.logit_bias)
            bias[1:] = -torch.log(pos_weight)
            net.logit_bias.copy_(bias)
            torch.save({"model": net.state_dict(), "epoch": epoch + 1, "horizon": HORIZON, "L": L, "arch": args.arch, "hid": args.hid}, args.out)
            if args.keep_epochs:
                torch.save({"model": net.state_dict(), "epoch": epoch + 1, "horizon": HORIZON, "L": L, "arch": args.arch, "hid": args.hid}, f"{args.out}.ep{epoch + 1}")
            msg += "  *"
        print(msg, flush=True)
        if time.time() > deadline:
            print("limite de tiempo alcanzado", flush=True)
            break
    print("checkpoint:", args.out, flush=True)


if __name__ == "__main__":
    main()
