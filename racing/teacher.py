"""Profesor privilegiado: sigue la linea de carrera y decide nitro, derrape e items con el estado completo.

Solo se usa para ENTRENAR (generar demostraciones y etiquetas auxiliares); el agente final solo ve RGB.
Convencion: plano (x, z); X derecha, Z adelante; lateral y steer positivos = DERECHA (steer se calibra con
`python racing/test_teacher.py --calibrate`).

Items (ids verificados en pystk2): 1 BUBBLEGUM, 2 CAKE, 3 BOWLING, 4 ZIPPER, 5 PLUNGER, 6 SWITCH,
7 SWATTER, 8 RUBBERBALL, 9 PARACHUTE, 10 ANVIL.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from raceline import Raceline

ZIPPER, BUBBLEGUM, SWATTER = 4, 1, 7
HAZARDS = (1, 4)                  # ids de PISTA: BANANA, BUBBLEGUM (trampas/ralentizadores en el suelo)
SHOOT_FWD = {2, 3, 5, 8}          # cake, bowling, plunger, rubberball
USE_NOW = {6, 9, 10}              # switch, parachute, anvil: efecto no verificado -> usarlos pronto
NOOP = {"steer": 0.0, "acceleration": 0.0, "brake": False, "nitro": False, "drift": False, "fire": False,
        "rescue": False}


@dataclass
class TeacherParams:
    steer_sign: float = -1.0      # medido en el simulador: en el plano (u,z) steer>0 REDUCE el rumbo (gira a la izquierda)
    look_min: float = 5.0
    look_gain: float = 0.55
    look_max: float = 22.0
    kp: float = 1.0               # ganancia sobre el steer de pure pursuit
    brake_margin: float = 4.0     # m/s por encima de v_ref para frenar
    use_nitro: bool = True
    use_drift: bool = True
    use_items: bool = True
    drift_kappa: float = 0.045
    drift_speed: float = 13.0
    boost_extra: float = 5.0      # m/s de velocidad adicional que se asume con nitro
    boost_horizon: float = 100.0  # m hacia adelante que se revisan
    boost_brake: float = 7.0      # m/s^2, deceleracion conservadora para la comprobacion
    stuck_steps: int = 45         # 1.5 s a 30 Hz
    reverse_steps: int = 36
    noise_steer: float = 0.0      # DART: ruido gaussiano sobre el steer del profesor (se etiqueta SIN ruido)
    v_scale: float = 1.4         # escala del perfil de velocidad (>1 = mas agresivo)
    pick_items: bool = True       # desviarse un poco para recoger cajas (0) y nitro (2 grande, 3 pequeno)
    pick_lat: float = 3.5         # m de desvio lateral maximo para ir a por un item
    avoid_hazards: bool = True    # esquivar platanos y chicles
    avoid_clear: float = 2.2      # m de separacion lateral al pasar junto a un obstaculo
    avoid_reach_min: float = 6.0  # distancia de anticipacion = min + gain * v
    avoid_reach_gain: float = 0.9
    fire_hold: int = 5            # pasos extra con fire activo (mas cuadros positivos para imitar)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class Teacher:
    rl: Raceline
    p: TeacherParams = field(default_factory=TeacherParams)
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    def __post_init__(self):
        self.reset()

    def reset(self):
        self.idx = None
        self.slow = 0
        self.rev_left = 0
        self.rev_tries = 0
        self.rev_dir = 1.0
        self.fire_left = 0
        self.fire_cool = 0
        self.steps = 0
        self.rescues = 0
        self.avoiding = False

    # ------------------------------------------------------------------ geometria
    @staticmethod
    def plane(loc):
        """(x, y, z) del mundo -> (u, z) = (-x, z), el plano espejado donde la derecha es +u (ver raceline.Track)."""
        return np.array([-loc[0], loc[2]])

    @staticmethod
    def kart_frame(k):
        loc = Teacher.plane(k["location"])
        h = Teacher.plane(k["front"]) - loc
        h = h / (np.linalg.norm(h) + 1e-9)
        return loc, h

    def _locate(self, loc, k):
        if self.idx is None:
            cand = np.where(self.rl.node == k["node"])[0]
            if len(cand):
                self.idx = int(cand[np.argmin(np.linalg.norm(self.rl.P[cand] - loc, axis=1))])
            else:
                self.idx = self.rl.nearest(loc)
        else:
            self.idx = self.rl.nearest(loc, self.idx, window=80)
        return self.idx

    def labels(self, state, slot=0) -> dict:
        """Etiquetas auxiliares privilegiadas (sin ruido) para el estado actual."""
        k = next(x for x in state["karts"] if x["id"] == slot)
        loc, h = self.kart_frame(k)
        i = self._locate(loc, k)
        rl = self.rl
        t = rl.P[(i + 1) % rl.m] - rl.P[i - 1]
        t /= np.linalg.norm(t) + 1e-9
        head_err = _wrap(math.atan2(h[0], h[1]) - math.atan2(t[0], t[1]))
        kap = [float(np.clip(rl.kappa[rl.ahead(i, d)], -0.5, 0.5)) for d in (8, 20, 40)]
        vref = [float(rl.v_ref[rl.ahead(i, d)]) for d in (10, 25)]
        right = np.array([h[1], -h[0]])
        opp_ahead, opp_behind = None, None
        for o in state["karts"]:
            if o["id"] == slot:
                continue
            d = self.plane(o["location"]) - loc
            fd, ld = float(d @ h), float(d @ right)
            if abs(ld) < 25 and 0 < fd < 60 and (opp_ahead is None or fd < opp_ahead[0]):
                opp_ahead = (fd, ld, float(o["speed"]))
            if abs(ld) < 25 and -40 < fd < 0 and (opp_behind is None or -fd < opp_behind[0]):
                opp_behind = (-fd, ld, float(o["speed"]))
        return {
            "lat": rl.lateral(loc, i), "head_err": head_err, "kappa": kap, "vref": vref, "idx": i,
            "opp_ahead": opp_ahead, "opp_behind": opp_behind, "item": int(k["powerup"]["type"]),
            "item_num": int(k["powerup"]["num"]), "skid": float(k["skeed_factor"] or 0.0), "energy": float(k["energy"]),
            "speed": float(k["speed"]), "on_road": bool(k["is_on_road"]),
        }

    # ------------------------------------------------------------------ control
    def act(self, state, slot=0):
        """-> (accion dict, etiquetas dict). La accion lleva el ruido DART si esta activo; las etiquetas no."""
        p, rl = self.p, self.rl
        self.steps += 1
        k = next(x for x in state["karts"] if x["id"] == slot)
        if state["phase"] in ("READY_PHASE", "SET_PHASE", "TRACK_INTRO_PHASE"):
            return dict(NOOP), self.labels(state, slot)
        lab = self.labels(state, slot)
        loc, h = self.kart_frame(k)
        v, i = lab["speed"], lab["idx"]
        a = dict(NOOP)
        self.avoiding = False

        # --- atasco -> reversa -> rescue
        self.slow = self.slow + 1 if (v < 1.0 and self.steps > 90) else 0
        if self.rev_left > 0:
            self.rev_left -= 1
            a.update(steer=float(np.clip(-self.rev_dir * p.steer_sign, -1, 1)), brake=True)
            return a, lab
        if self.slow >= p.stuck_steps:
            self.slow = 0
            self.rev_tries += 1
            if self.rev_tries > 2:
                self.rev_tries = 0
                self.rescues += 1
                a["rescue"] = True
                return a, lab
            self.rev_left = p.reverse_steps
            self.rev_dir = 1.0 if lab["lat"] < 0 else -1.0  # reversa girando hacia el lado contrario a la linea
            return a, lab
        if v > 3.0:
            self.rev_tries = 0

        # --- direccion: pure pursuit hacia la linea
        Ld = float(np.clip(p.look_min + p.look_gain * v, p.look_min, p.look_max))
        target = rl.P[rl.ahead(i, Ld)]
        if p.pick_items:
            it = self._pick_item(state, loc, h, i, v)
            if it is not None:
                target = it
        if p.avoid_hazards:
            pt = self._avoid(state, k, loc, i, h, v, target)
            if pt is not None:
                target, self.avoiding = pt, True
                Ld = max(float(np.linalg.norm(pt - loc)), 4.0)   # objetivo cercano: girar lo necesario para llegar a el
        d = target - loc
        alpha = _wrap(math.atan2(d[0], d[1]) - math.atan2(h[0], h[1]))   # > 0 = objetivo a la derecha
        kappa_cmd = 2.0 * math.sin(alpha) / max(Ld, 1.0)
        wb = float(k.get("wheel_base") or 1.0)
        dmax = float(k.get("max_steer_angle") or 0.5)
        steer = math.atan(wb * kappa_cmd) / max(dmax, 1e-3)
        steer = float(np.clip(p.kp * steer * p.steer_sign, -1.0, 1.0))
        a["steer"] = steer

        # --- velocidad: perfil de la linea (minimo en ~1.2 s hacia adelante)
        span = max(int(1.2 * max(v, 6.0) / rl.ds), 1)
        vt = float(min(rl.v_ref[(i + j) % rl.m] for j in range(0, span + 1))) * p.v_scale
        a["acceleration"] = 1.0 if v < vt + 1.0 else 0.0
        if v > vt + p.brake_margin:
            a["brake"], a["acceleration"] = True, 0.0

        # --- derrape: mantener en curvas cerradas rapidas (el bono se obtiene al soltar)
        kap_ahead = max(abs(lab["kappa"][0]), abs(lab["kappa"][1]))
        if p.use_drift and not self.avoiding and k["is_on_road"] and v > p.drift_speed and kap_ahead > p.drift_kappa and abs(steer) > 0.45:
            a["drift"] = True

        # --- nitro: solo si yendo mas rapido aun se puede frenar a tiempo para todo el perfil de velocidad
        if (p.use_nitro and k["energy"] > 0.5 and k["is_on_road"] and v > 10.0 and not a["brake"]
                and self._can_boost(i, v + p.boost_extra)):
            a["nitro"] = True

        # --- items
        if p.use_items:
            a["fire"] = self._fire(k, lab)

        if p.noise_steer > 0:
            a["steer"] = float(np.clip(a["steer"] + self.rng.normal(0, p.noise_steer), -1, 1))
        return a, lab

    GOOD_ITEMS = (0, 2, 3)  # BONUS_BOX, NITRO_BIG, NITRO_SMALL (ids de pista, pystk2)

    def _pick_item(self, state, loc, h, i, v):
        """Punto (u, z) de un item util cercano al camino que merece un pequeno desvio, o None."""
        right = np.array([h[1], -h[0]])
        best, best_fd = None, 1e9
        reach = 12.0 + 1.2 * v
        for it in state.get("items", ()):
            if it["type"] not in self.GOOD_ITEMS:
                continue
            q = self.plane(it["location"])
            d = q - loc
            fd, ld = float(d @ h), float(d @ right)
            if not (3.0 < fd < reach) or abs(ld) > min(self.p.pick_lat, 0.5 + 0.35 * fd):
                continue
            j = self.rl.nearest(q, i, window=120)
            if abs(self.rl.lateral(q, j)) > self.p.pick_lat + 1.5:
                continue
            if fd < best_fd:
                best, best_fd = q, fd
        return best

    def _center_lat(self, pos, i) -> float:
        """Desvio con signo respecto a la linea CENTRAL de la pista (m)."""
        rl = self.rl
        t = rl.P[(i + 1) % rl.m] - rl.P[i - 1]
        t = t / (np.linalg.norm(t) + 1e-9)
        d = pos - rl.center[i]
        return float(d[0] * t[1] - d[1] * t[0])

    def _avoid(self, state, k, loc, i, h, v, target):
        """Si hay un platano/chicle sobre la trayectoria hacia `target`, punto (u, z) para pasar a su lado; si no, None."""
        p, rl = self.p, self.rl
        d = target - loc
        u = d / (np.linalg.norm(d) + 1e-9)
        uright = np.array([u[1], -u[0]])
        reach = p.avoid_reach_min + p.avoid_reach_gain * max(v, 0.0)
        best = None
        for it in state.get("items", ()):
            if it["type"] not in HAZARDS or abs(it["location"][1] - k["location"][1]) > 3.0:
                continue
            q = self.plane(it["location"])
            r = q - loc
            fd, along, cross = float(r @ h), float(r @ u), float(r @ uright)   # cross > 0: obstaculo a la derecha
            if fd < 1.5 or not (0.0 < along < reach) or abs(cross) >= p.avoid_clear:
                continue
            if best is None or along < best[0]:
                best = (along, cross, q)
        if best is None:
            return None
        _, cross, q = best
        side = -1.0 if cross >= 0 else 1.0   # pasar por el lado contrario
        for s in (side, -side):
            pt = q + uright * s * p.avoid_clear
            j = rl.nearest(pt, i, window=120)
            if abs(self._center_lat(pt, j)) <= rl.hw[j] - 0.3:   # el punto debe seguir dentro de la pista
                return pt
        return q + uright * side * p.avoid_clear

    def _can_boost(self, i, v_boost) -> bool:
        """True si desde v_boost se puede frenar (a_brake conservadora) hasta v_ref en cada muestra de los proximos horizon m."""
        rl, p = self.rl, self.p
        n = int(p.boost_horizon / rl.ds)
        j = (i + np.arange(1, n + 1)) % rl.m
        dist = np.arange(1, n + 1) * rl.ds
        return bool(np.all(v_boost ** 2 <= (rl.v_ref[j] * p.v_scale) ** 2 + 2.0 * p.boost_brake * dist))

    def _fire(self, k, lab) -> bool:
        if self.fire_left > 0:
            self.fire_left -= 1
            return True
        if self.fire_cool > 0:
            self.fire_cool -= 1
            return False
        typ, num = lab["item"], lab["item_num"]
        if num <= 0 or typ == 0:
            return False
        fire = False
        oa, ob = lab["opp_ahead"], lab["opp_behind"]
        if typ == ZIPPER:
            fire = lab["on_road"] and lab["speed"] > 6.0
        elif typ in SHOOT_FWD:
            fire = oa is not None and 4.0 < oa[0] < 45.0 and abs(oa[1]) < 2.5 + 0.06 * oa[0]
        elif typ == BUBBLEGUM:
            fire = ob is not None and 3.0 < ob[0] < 18.0 and abs(ob[1]) < 3.0
        elif typ == SWATTER:
            fire = any(abs(o) < 6.0 for o in ([oa[0]] if oa else []) + ([ob[0]] if ob else []))
        elif typ in USE_NOW:
            fire = self.steps % 90 == 0
        if fire:
            self.fire_left, self.fire_cool = self.p.fire_hold, 15
        return fire
