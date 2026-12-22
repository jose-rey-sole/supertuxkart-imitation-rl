"""Afina N2 imitando al profesor en los cuadros recolectados por collect_n2.py, anclado al modelo de partida.

- Volante, acelerador, freno y (poco) derrape: se imita al profesor donde su etiqueta es valida (kart en marcha).
- Nitro, objeto y rescate: se conservan como en el modelo de partida (destilacion), y la conduccion tambien donde el
  profesor no es valido. Aumentos: desplazamiento, color/luz y espejo.
Uso: python fusion/train_dagger_n2.py --data imitation/dagger_n2_r1 --init fusion/weights/BEST_pc2_it270.pt --out fusion/weights/dag1.pt"""
import argparse
import copy
import json
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import load_fusion  # noqa: E402


def augment(x, y, g):
    """x [B,2,H,W,3] float 0..255, y [B,7]. Mismo cambio en los dos cuadros."""
    b = len(x)
    flip = torch.rand(b, device=x.device, generator=g) < 0.5
    x = torch.where(flip[:, None, None, None, None], x.flip(3), x)
    y = y.clone()
    y[:, 0] = torch.where(flip, -y[:, 0], y[:, 0])
    r = torch.rand(b, 5, device=x.device, generator=g)
    gain = 0.85 + 0.3 * r[:, 0:3]
    bias = (r[:, 3] - 0.5) * 30
    contrast = 0.8 + 0.4 * r[:, 4]
    x = ((x - 128) * contrast[:, None, None, None, None] + 128 + bias[:, None, None, None, None]) * gain[:, None, None, None, :]
    x = x.clamp(0, 255)
    dy, dx = (int(v) for v in torch.randint(-4, 5, (2,), device=x.device, generator=g))
    rows = (torch.arange(x.shape[2], device=x.device) - dy).clamp(0, x.shape[2] - 1)
    cols = (torch.arange(x.shape[3], device=x.device) - dx).clamp(0, x.shape[3] - 1)
    x = x.index_select(2, rows).index_select(3, cols)          # relleno de borde, sin envolver
    return x.to(torch.uint8), y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--anchor", default=None, help="modelo cuyas acciones se conservan (por defecto --init)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--teacher-weight", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = torch.device("cuda")
    sets = []
    for d in args.data:
        meta = json.loads((Path(d) / "meta.json").read_text(encoding="utf-8"))
        sets.append((np.load(Path(d) / "pairs.npy", mmap_mode="r"), np.load(Path(d) / "labels.npy")[: meta["n"]]))
    sizes = [len(l) for _, l in sets]
    off = np.cumsum([0] + sizes)
    Y = np.concatenate([l for _, l in sets])
    n = len(Y)
    chunks = rng.permutation(n // 8)                      # bloques de 8 seguidos: lectura rapida y buena mezcla
    nval = max(len(chunks) // 20, 1)
    val_c, tr_c = chunks[:nval], chunks[nval:]
    print(f"muestras {n} (validas {100 * Y[:, 6].mean():.0f} %) de {len(sets)} carpetas", flush=True)

    def read(idx):
        idx = np.sort(idx)
        xs = np.empty((len(idx), 2, 90, 160, 3), np.uint8)
        for k, (frames, _) in enumerate(sets):
            m = (idx >= off[k]) & (idx < off[k + 1])
            if m.any():
                xs[m] = frames[idx[m] - off[k]]
        return xs, Y[idx]

    net = load_fusion(args.init, dev)
    ref = load_fusion(args.anchor or args.init, dev).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    net.eval()                                            # estadisticas de BatchNorm congeladas
    g = torch.Generator(device=dev); g.manual_seed(args.seed)
    per = args.batch // 8
    steps = args.epochs * (len(tr_c) // per)
    opt = torch.optim.AdamW([p for k, p in net.named_parameters() if k != "log_std"], lr=args.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.15)
    drive, skill = [0, 1, 2, 4], [3, 5, 6]

    def loss_fn(o, r, y):
        v = y[:, 6]
        ts = F.smooth_l1_loss(torch.tanh(o[:, 0]), y[:, 0], beta=0.1, reduction="none") * 3
        ta = F.smooth_l1_loss(torch.sigmoid(o[:, 1]), y[:, 1], beta=0.1, reduction="none")
        tb = F.binary_cross_entropy_with_logits(o[:, 2], y[:, 2], pos_weight=torch.tensor(3.0, device=dev), reduction="none")
        td = F.binary_cross_entropy_with_logits(o[:, 4], y[:, 4], reduction="none") * 0.3
        teach = (ts + ta + tb + td) * v
        keep = F.binary_cross_entropy_with_logits(o[:, skill], torch.sigmoid(r[:, skill]), reduction="none") \
            - F.binary_cross_entropy_with_logits(r[:, skill], torch.sigmoid(r[:, skill]), reduction="none")
        hold = F.smooth_l1_loss(o[:, drive], r[:, drive], beta=0.5, reduction="none").mean(-1)
        return (args.teacher_weight * teach + keep.sum(-1) + (0.15 + 0.85 * (1 - v)) * hold).mean()

    @torch.no_grad()
    def evaluate():
        err, cnt, drift = 0.0, 0.0, 0.0
        for s in range(0, len(val_c), per):
            idx = (val_c[s:s + per, None] * 8 + np.arange(8)).ravel()
            x, y = read(idx)
            x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o, r = net(x)["act"][:, -1].float(), ref(x)["act"][:, -1].float()
            err += float((torch.abs(torch.tanh(o[:, 0]) - y[:, 0]) * y[:, 6]).sum()); cnt += float(y[:, 6].sum())
            drift += float(torch.abs(torch.tanh(o[:, 0]) - torch.tanh(r[:, 0])).sum())
        return err / max(cnt, 1), drift / (len(val_c) * 8)

    e0, _ = evaluate()
    print(f"antes: error de volante contra el profesor {e0:.3f}", flush=True)
    t0 = time.time()
    for ep in range(args.epochs):
        order = rng.permutation(tr_c)
        q: queue.Queue = queue.Queue(6)

        def producer():
            for s in range(0, len(order) // per * per, per):
                q.put(read((order[s:s + per, None] * 8 + np.arange(8)).ravel()))
            q.put(None)

        threading.Thread(target=producer, daemon=True).start()
        tot, it = 0.0, 0
        while (item := q.get()) is not None:
            x, y = torch.from_numpy(item[0]).to(dev).float(), torch.from_numpy(item[1]).to(dev)
            x, y = augment(x, y, g)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = net(x)["act"][:, -1]
                with torch.no_grad():
                    r = ref(x)["act"][:, -1]
            loss = loss_fn(o.float(), r.float(), y)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step(); sch.step()
            tot, it = tot + float(loss.detach()), it + 1
        e, drift = evaluate()
        print(f"epoca {ep + 1}/{args.epochs} perdida {tot / max(it, 1):.4f} | error de volante contra el profesor {e:.3f} | "
              f"cambio de volante respecto al ancla {drift:.3f} | {time.time() - t0:.0f} s", flush=True)
        torch.save(net.checkpoint(ep + 1), args.out)
        torch.save(net.checkpoint(ep + 1), f"{args.out}.ep{ep + 1}")
    print("TERMINADO", args.out, flush=True)


if __name__ == "__main__":
    main()
