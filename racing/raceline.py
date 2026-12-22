"""Linea de carrera por pista a partir de la geometria privilegiada (track.npz / env.track).

Geometria (verificada con los datos): path_nodes[i] = (inicio, fin) del segmento de linea central del nodo i,
en (x, y, z) con Y arriba -> el plano de la pista es (x, z). path_width[i] = ancho del nodo (se usa como
ancho total, con margen: los humanos llegan a 0.8 de path_width en pista, asi que es conservador).

Pasos: (1) ruta cerrada por el grafo de sucesores (vuelta mas corta si hay atajos), (2) remuestreo uniforme,
(3) curvatura minima con restricciones de ancho (conjunto activo), (4) perfil de velocidad adelante-atras.
Convencion lateral: alpha > 0 = a la DERECHA del sentido de marcha (X derecha, Z adelante).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

DS = 2.0  # m entre muestras de la linea


@dataclass
class Track:
    a: np.ndarray        # [N,2] inicio de cada segmento (x,z)
    b: np.ndarray        # [N,2] fin de cada segmento
    y: np.ndarray        # [N,2] altura en inicio/fin
    width: np.ndarray    # [N]
    succ: list           # lista de sucesores por nodo
    length: float

    @classmethod
    def from_arrays(cls, d) -> "Track":
        pn = np.asarray(d["path_nodes"], dtype=np.float64)
        so, sv = np.asarray(d["successor_offsets"]), np.asarray(d["successor_values"])
        succ = [sv[so[i]:so[i + 1]].tolist() for i in range(len(pn))]
        # Plano espejado (u, z) = (-x, z): el mundo es derecho con Y arriba, asi que +x queda a la IZQUIERDA del
        # sentido de marcha. En (u, z) la derecha es +u (steer > 0 gira a la derecha: calibrado en el simulador).
        flip = np.array([-1.0, 1.0])
        return cls(pn[:, 0][:, [0, 2]] * flip, pn[:, 1][:, [0, 2]] * flip, pn[:, :, 1], np.asarray(d["path_width"], np.float64),
                   succ, float(d["length"]))

    @classmethod
    def load(cls, path) -> "Track":
        return cls.from_arrays(np.load(path))


def seg_len(tr: Track) -> np.ndarray:
    return np.linalg.norm(tr.b - tr.a, axis=1)


def build_route(tr: Track, prefer: str = "shortest") -> list[int]:
    """Ruta cerrada desde el nodo 0 hasta volver a el. 'shortest' elige en cada rama el sucesor de menor
    distancia restante para completar la vuelta (toma atajos); 'longest' evita los atajos."""
    n, L = len(tr.a), seg_len(tr)
    sign = 1.0 if prefer == "shortest" else -1.0
    D = np.full(n, np.inf if prefer == "shortest" else -np.inf)
    for _ in range(n + 5):  # Bellman-Ford sobre el grafo de la vuelta
        changed = False
        for i in range(n):
            best = None
            for s in tr.succ[i]:
                v = 0.0 if s == 0 else D[s]
                if np.isinf(v):
                    continue
                best = v if best is None else (min(best, v) if prefer == "shortest" else max(best, v))
            if best is not None and (D[i] != L[i] + best):
                if np.isinf(D[i]) or (sign * (L[i] + best) < sign * D[i] - 1e-9):
                    D[i] = L[i] + best
                    changed = True
        if not changed:
            break
    route, i, seen = [0], 0, {0}
    while True:
        cand = [s for s in tr.succ[i]]
        if not cand:
            break
        nxt = min(cand, key=lambda s: sign * (0.0 if s == 0 else D[s]) if not np.isinf(D[s]) or s == 0 else 1e18)
        if nxt == 0 or nxt in seen:
            break
        route.append(nxt)
        seen.add(nxt)
        i = nxt
    return route


def resample(tr: Track, route: list[int], ds: float = DS):
    """Polilinea central de la ruta -> muestras uniformes: (c [M,2], y [M], node [M], hw [M])."""
    pts, ys, nodes = [], [], []
    for node in route:
        pts += [tr.a[node], tr.b[node]]
        ys += [tr.y[node][0], tr.y[node][1]]
        nodes += [node, node]
    pts, ys, nodes = np.array(pts), np.array(ys), np.array(nodes)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-6])
    pts, ys, nodes = pts[keep], ys[keep], nodes[keep]
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    total = s[-1]
    m = max(int(total // ds), 8)
    grid = np.linspace(0, total, m, endpoint=False)
    c = np.stack([np.interp(grid, s, pts[:, 0]), np.interp(grid, s, pts[:, 1])], axis=1)
    y = np.interp(grid, s, ys)
    idx = np.clip(np.searchsorted(s, grid, side="right") - 1, 0, len(nodes) - 1)
    node = nodes[idx]
    return c, y, node, tr.width[node] / 2.0, total / m


def _tangent_normal(c):
    t = np.roll(c, -1, 0) - np.roll(c, 1, 0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    n = np.stack([t[:, 1], -t[:, 0]], axis=1)  # derecha del sentido de marcha
    return t, n


def min_curvature(c, hw, margin=1.5, smooth=0.05, iters=60):
    """alpha [M] (m, + = derecha) que minimiza la suma de ||p_{i-1}-2p_i+p_{i+1}||^2 con |alpha| <= hw - margin."""
    m = len(c)
    _, nrm = _tangent_normal(c)
    lim = np.maximum(hw - margin, 0.3)
    D = -2.0 * np.eye(m) + np.roll(np.eye(m), 1, 0) + np.roll(np.eye(m), -1, 0)  # segunda diferencia ciclica
    Bx = D * nrm[:, 0][None, :]  # [M,M]: efecto de alpha_j sobre la componente x de e_i
    Bz = D * nrm[:, 1][None, :]
    B = np.concatenate([Bx, Bz], axis=0)
    g = np.concatenate([(D @ c)[:, 0], (D @ c)[:, 1]])
    d1 = np.roll(np.eye(m), -1, 0) - np.eye(m)  # suavizado de alpha (evita dientes de sierra)
    H = B.T @ B + smooth * (d1.T @ d1) + 1e-8 * np.eye(m)
    rhs = -B.T @ g
    alpha = np.zeros(m)
    fixed = np.zeros(m, bool)
    val = np.zeros(m)
    for _ in range(iters):
        free = ~fixed
        a = val.copy()
        if free.any():
            Hff = H[np.ix_(free, free)]
            r = rhs[free] - H[np.ix_(free, fixed)] @ val[fixed]
            a[free] = np.linalg.solve(Hff, r)
        over = (a > lim) | (a < -lim)
        newly = over & ~fixed
        if not newly.any():
            alpha = a
            break
        val[newly] = np.clip(a[newly], -lim[newly], lim[newly])
        fixed |= newly
    else:
        alpha = np.clip(a, -lim, lim)
    return np.clip(alpha, -lim, lim)


def curvature(P):
    """Curvatura con signo (1/m, + = giro a la derecha) de una polilinea cerrada."""
    t = np.roll(P, -1, 0) - P
    th = np.arctan2(t[:, 0], t[:, 1])
    d = np.roll(th, -1) - th
    d = (d + np.pi) % (2 * np.pi) - np.pi
    ds = np.linalg.norm(t, axis=1) + 1e-9
    k = d / ds
    return np.convolve(np.concatenate([k[-2:], k, k[:2]]), np.ones(5) / 5, mode="same")[2:-2]


def speed_profile(kappa, ds, v_top=24.0, a_lat=14.0, a_acc=5.0, a_brake=10.0, v_min=6.0):
    v = np.minimum(v_top, np.sqrt(a_lat / (np.abs(kappa) + 1e-4)))
    v = np.maximum(v, v_min)
    m = len(v)
    for _ in range(2):  # dos vueltas para cerrar el ciclo
        for i in range(m * 2 - 1, -1, -1):  # frenado hacia atras
            j, k = i % m, (i + 1) % m
            v[j] = min(v[j], np.sqrt(v[k] ** 2 + 2 * a_brake * ds))
        for i in range(m * 2):  # aceleracion hacia adelante
            j, k = i % m, (i + 1) % m
            v[k] = min(v[k], np.sqrt(v[j] ** 2 + 2 * a_acc * ds))
    return v


@dataclass
class Raceline:
    P: np.ndarray        # [M,2] puntos (x,z) de la linea
    y: np.ndarray        # [M]
    s: np.ndarray        # [M] arco acumulado
    kappa: np.ndarray    # [M]
    v_ref: np.ndarray    # [M]
    node: np.ndarray     # [M] nodo de la pista al que pertenece cada muestra
    hw: np.ndarray       # [M] semiancho
    alpha: np.ndarray    # [M] desplazamiento respecto a la linea central
    center: np.ndarray   # [M,2]
    ds: float
    length: float

    @property
    def m(self):
        return len(self.P)

    def nearest(self, pos, hint=None, window=60):
        """Indice de la muestra mas cercana a pos (x,z); con hint busca solo en una ventana ciclica."""
        if hint is None:
            return int(np.argmin(np.linalg.norm(self.P - pos, axis=1)))
        idx = (hint + np.arange(-window // 4, window)) % self.m
        return int(idx[np.argmin(np.linalg.norm(self.P[idx] - pos, axis=1))])

    def ahead(self, i, dist):
        return (i + int(round(dist / self.ds))) % self.m

    def lateral(self, pos, i):
        """Desvio con signo respecto a la linea (m, + = el kart esta a la derecha de la linea)."""
        t = self.P[(i + 1) % self.m] - self.P[i - 1]
        t = t / (np.linalg.norm(t) + 1e-9)
        d = pos - self.P[i]
        return float(d[0] * t[1] - d[1] * t[0])

    def save(self, path):
        np.savez_compressed(path, **{k: getattr(self, k) for k in
                                     ("P", "y", "s", "kappa", "v_ref", "node", "hw", "alpha", "center")},
                            ds=self.ds, length=self.length)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        return cls(d["P"], d["y"], d["s"], d["kappa"], d["v_ref"], d["node"], d["hw"], d["alpha"], d["center"],
                   float(d["ds"]), float(d["length"]))


def compute_raceline(tr: Track, prefer="shortest", margin=1.5, **speed_kw) -> Raceline:
    route = build_route(tr, prefer)
    c, y, node, hw, ds = resample(tr, route)
    alpha = min_curvature(c, hw, margin)
    _, nrm = _tangent_normal(c)
    P = c + alpha[:, None] * nrm
    kappa = curvature(P)
    s = np.arange(len(P)) * ds
    return Raceline(P, y, s, kappa, speed_profile(kappa, ds, **speed_kw), node, hw, alpha, c, ds, ds * len(P))


def save_png(path, img):
    """PNG RGB uint8 [H,W,3] sin dependencias (zlib)."""
    import struct
    import zlib
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[r].tobytes() for r in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def render(tr: Track, rl: Raceline, path, size=900):
    """Vista cenital: bordes (gris), linea central (azul), linea de carrera coloreada por velocidad (verde->rojo)."""
    allp = np.concatenate([tr.a, tr.b])
    lo, hi = allp.min(0), allp.max(0)
    sc = (size - 40) / max(hi - lo)
    img = np.full((size, size, 3), 255, np.uint8)

    def px(p):
        q = (p - lo) * sc + 20
        return np.clip(q[..., 0].astype(int), 0, size - 1), np.clip(size - 1 - q[..., 1].astype(int), 0, size - 1)

    def dots(P, color, k=1):
        x, z = px(P)
        for dx in range(-k, k + 1):
            for dz in range(-k, k + 1):
                img[np.clip(z + dz, 0, size - 1), np.clip(x + dx, 0, size - 1)] = color

    t = np.roll(rl.center, -1, 0) - np.roll(rl.center, 1, 0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    n = np.stack([t[:, 1], -t[:, 0]], axis=1)
    dots(rl.center + n * rl.hw[:, None], (170, 170, 170))
    dots(rl.center - n * rl.hw[:, None], (170, 170, 170))
    dots(tr.a, (90, 90, 255))
    f = (rl.v_ref - rl.v_ref.min()) / (np.ptp(rl.v_ref) + 1e-9)
    for i in range(rl.m):
        col = (int(255 * (1 - f[i])), int(200 * f[i]), 0)
        dots(rl.P[i:i + 1], col, 1)
    save_png(path, img)
