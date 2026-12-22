"""Lado del SIMULADOR del RL hibrido (profesor-estudiante -> RL): observacion privilegiada del critico, recompensa y
proceso trabajador. Todo lo privilegiado se usa SOLO para entrenar (critico y recompensa); el actor solo recibe RGB.

Basado en: critico asimetrico con puntos de pista y rivales + recompensa de adelantamiento (agentes visuales de Gran
Turismo 7, arXiv 2406.12563 y 2504.09021). La parte de entrenamiento esta en train_rl_hybrid.py.
"""
from __future__ import annotations

import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _d in ("src", "racing", "imitation", "fusion"):
    if str(ROOT / _d) not in sys.path:
        sys.path.insert(0, str(ROOT / _d))

TRACKS = ["abyss", "black_forest", "candela_city", "cocoa_temple", "cornfield_crossing", "fortmagma",
          "gran_paradiso_island", "hacienda", "lighthouse", "minigolf", "olivermath", "ravenbridge_mansion",
          "sandtrack", "scotland", "snowmountain", "snowtuxpeak", "stk_enterprise", "volcano_island",
          "xr591", "zengarden"]   # sin 'mines' (hace caer el motor)
LOOKAHEAD = (3, 6, 10, 15, 20, 28, 36, 48, 60, 80)           # m por delante sobre la pista
HAZARDS, BOXES, NITROS = (1, 4), (0,), (2, 3)               # ids de items de PISTA
CRITIC_DIM = 33 + 5 * len(LOOKAHEAD) + 3 * (5 + 3 + 3) + 7 * 5

# Pesos de la recompensa (antes de la escala global que aplica el entrenamiento)
W = dict(progress=0.10, time=0.005, offroad=0.0025, stall=0.05, rev=0.04, crash=0.10, hazard=1.0, overtake=0.02,
         steer=0.01, hoard=0.005, item=0.2, aim=0.8, pick=0.25, nitro=0.03, lap=3.0, finish=10.0, place=2.0, stuck=4.0,
         drift=0.0,
         # terminos de la receta completa (0 = apagados; las recetas anteriores no cambian)
         rank=0.0, strike=0.0, dodge=0.0, hit=0.0, escape=0.0,
         slow=0.0, noaccel=0.0, seekbox=0.0, chase=0.0, threat=0.0,
         avoid_side=0.0, vehicle_contact=0.0, pass_side=0.0)

# Coeficientes iniciales sobre la receta G3, antes de reward_scale.
AGGRESSIVE_REWARD = dict(
    progress=0.25, time=0.04, finish=20.0, place=6.0, rank=0.5, overtake=0.03,
    drift=0.02, nitro=0.04, stuck=8.0, stall=0.1, escape=2.0, offroad=0.005,
    slow=0.10, noaccel=0.06, pick=1.2, item=0.5, aim=1.2, strike=3.0,
    seekbox=0.35, chase=0.18, hazard=5.0, hit=1.5, dodge=1.4, threat=0.14,
    avoid_side=0.5, vehicle_contact=2.5, pass_side=2.0,
)
BAD_ATTACH = (0, 1, 2)       # paracaidas, yunque, bomba encima del kart
SHOTS = (2, 3, 5, 8)         # pastel, bola, desatascador, pelota: van contra un rival de adelante


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def plane(v):
    return np.array([-v[0], v[2]], dtype=np.float64)


def me(state):
    return next(k for k in state["karts"] if k["id"] == 0)


class TrackInfo:
    """Geometria de la pista para el critico (linea de carrera y centro)."""
    def __init__(self, arrays):
        from raceline import Track, compute_raceline
        tr = Track.from_arrays(arrays)
        self.rl = compute_raceline(tr)
        self.length = float(tr.length)


def critic_obs(state, info: TrackInfo, ctx) -> np.ndarray:
    rl = info.rl
    k = me(state)
    loc, front = plane(k["location"]), plane(k["front"])
    h = front - loc
    h = h / (np.linalg.norm(h) + 1e-9)
    right = np.array([h[1], -h[0]])
    if ctx.get("idx") is None:
        i = rl.nearest(loc)
    else:
        i = rl.nearest(loc, ctx["idx"], window=80)
        if np.linalg.norm(rl.P[i] - loc) > 40.0:   # rescate / salto: busqueda global
            i = rl.nearest(loc)
    ctx["idx"] = i
    # --- propio (33)
    vl = k.get("velocity_lc")
    vl = vl if vl is not None else (0.0, 0.0, 0.0)
    av = k.get("angular_velocity")
    av = av if av is not None else (0.0, 0.0, 0.0)
    pw = np.zeros(11); pw[min(max(int(k["powerup"]["type"]), 0), 10)] = 1.0
    t = rl.P[(i + 1) % rl.m] - rl.P[i - 1]
    t = t / (np.linalg.norm(t) + 1e-9)
    herr = _wrap(math.atan2(h[0], h[1]) - math.atan2(t[0], t[1]))
    dc = loc - rl.center[i]
    lat_c = float(dc[0] * t[1] - dc[1] * t[0]) / max(float(rl.hw[i]), 1.0)
    own = [k["speed"] / 30.0, float(vl[0]) / 10.0, float(vl[2]) / 30.0, float(av[1]) / 3.0, float(bool(k["is_on_road"])),
           float(k["energy"]) / 10.0, k["powerup"]["num"] / 3.0, k["finished_laps"] / 3.0, k["position"] / 8.0,
           k["overall_distance"] / max(info.length * ctx["laps"], 1.0), ctx["stall_n"] / 90.0, ctx["hold_n"] / 300.0,
           ctx["steps"] / max(ctx["max_steps"], 1), ctx["slow"] / 90.0, ctx["neg_n"] / 60.0, ctx["prev_steer"],
           float(k["attachment"]["type"]) / 10.0, float(k["attachment"]["time_left"]) / 10.0,
           lat_c, math.sin(herr), math.cos(herr), info.length / 1000.0]
    own = np.concatenate([np.array(own, np.float64), pw])
    # --- pista por delante (5 por punto), en el marco del kart
    track = []
    for d in LOOKAHEAD:
        j = rl.ahead(i, d)
        r = rl.center[j] - loc
        q = rl.P[j] - loc
        track += [float(r @ h) / 50.0, float(r @ right) / 20.0, float(q @ right) / 20.0, float(rl.hw[j]) / 10.0,
                  float(rl.v_ref[j]) / 30.0]
    # --- items cercanos: obstaculos (5), cajas (3), nitro (3)
    groups = {HAZARDS: [], BOXES: [], NITROS: []}
    for it in state.get("items", ()):
        for g in groups:
            if it["type"] in g and abs(it["location"][1] - k["location"][1]) < 4.0:
                r = plane(it["location"]) - loc
                fd, ld = float(r @ h), float(r @ right)
                if -3.0 < fd < 60.0 and abs(ld) < 20.0:
                    groups[g].append((fd * fd + ld * ld, fd, ld))
    items = []
    for g, n in ((HAZARDS, 5), (BOXES, 3), (NITROS, 3)):
        near = sorted(groups[g])[:n]
        for _, fd, ld in near:
            items += [1.0, fd / 20.0, ld / 5.0]
        items += [0.0, 0.0, 0.0] * (n - len(near))
    # --- rivales (7 x 5), los mas cercanos primero
    opp = []
    for o in sorted((o for o in state["karts"] if o["id"] != 0),
                    key=lambda o: abs(o["overall_distance"] - k["overall_distance"]))[:7]:
        r = plane(o["location"]) - loc
        opp.append([float(r @ h) / 30.0, float(r @ right) / 10.0, (o["speed"] - k["speed"]) / 10.0,
                    (o["overall_distance"] - k["overall_distance"]) / 50.0, float(bool(o["has_finished_race"]))])
    opp += [[0.0] * 5] * (7 - len(opp))
    out = np.concatenate([own, np.array(track), np.array(items), np.array(opp).ravel()]).astype(np.float32)
    assert out.shape[0] == CRITIC_DIM, out.shape
    return np.clip(np.nan_to_num(out), -5.0, 5.0)


def reward_step(s0, s1, act, ctx) -> float:
    """Recompensa de un paso de politica. Actualiza contadores y estadisticas de ctx."""
    k0, k1 = me(s0), me(s1)
    st = ctx["stats"]
    raw = float(k1["overall_distance"] - k0["overall_distance"])
    dd = 0.0 if abs(raw) > 20.0 else float(np.clip(raw, -4.0, 4.0))   # el salto al salir de parrilla no es progreso
    v0, v1 = float(k0["speed"]), float(k1["speed"])
    on_road = bool(k1["is_on_road"])
    r = W["progress"] * dd - W["time"]
    if abs(raw) <= 20.0:
        ctx["dist"] += raw                  # distancia recorrida SIN el salto del contador al cruzar la salida
    if not on_road:
        r -= W["offroad"] * max(v1, 0.0); st["off_steps"] += 1
    ctx["stall_n"] = ctx["stall_n"] + 1 if abs(v1) < 1.0 else 0
    if ctx["stall_n"] > 15:
        r -= W["stall"]; st["stall_steps"] += 1
    ctx["neg_n"] = ctx["neg_n"] + 1 if v1 < -1.0 else 0
    if ctx["neg_n"] > 45:
        r -= W["rev"]
    if v0 > 8.0 and v0 - v1 > 6.0:
        r -= min(3.0, W["crash"] * (v0 - v1)); st["crashes"] += 1
    # obstaculos del suelo (platanos / chicles)
    loc = np.asarray(k1["location"], dtype=np.float64)
    for it in s0.get("items", ()):   # s0: el objeto puede desaparecer justo al tocarlo
        if it["type"] in HAZARDS:
            q = np.asarray(it["location"], dtype=np.float64)
            if np.linalg.norm(q - loc) < 1.3:
                key = (int(round(q[0])), int(round(q[2])))
                if ctx["steps"] - ctx["touched"].get(key, -999) > 90:
                    r -= W["hazard"]; st["hazards"] += 1
                ctx["touched"][key] = ctx["steps"]
    # adelantamientos (Sony): ventana de -20 a +40 m
    prev = {o["id"]: o for o in s0["karts"]}
    for o in s1["karts"]:
        if o["id"] == 0 or o["id"] not in prev or o["has_finished_race"]:
            continue
        gap = o["overall_distance"] - k1["overall_distance"]
        if -20.0 < gap < 40.0:
            do = o["overall_distance"] - prev[o["id"]]["overall_distance"]
            if abs(do) < 20.0 and abs(raw) < 20.0:
                r += W["overtake"] * float(np.clip(raw - do, -3.0, 3.0))
    r -= W["steer"] * abs(act["steer"] - ctx["prev_steer"])
    ctx["prev_steer"] = float(act["steer"])
    # objetos
    n0, n1 = k0["powerup"]["num"], k1["powerup"]["num"]
    ctx["hold_n"] = ctx["hold_n"] + 1 if n1 > 0 else 0
    if ctx["hold_n"] > 180:
        r -= W["hoard"]
    if n1 < n0 and act["fire"]:
        r += W["item"]; st["item_uses"] += 1
        typ = int(k0["powerup"]["type"])
        gaps = [o["overall_distance"] - k1["overall_distance"] for o in s1["karts"]
                if o["id"] != 0 and not o["has_finished_race"]]
        useful = (typ == 4 or (typ in (2, 3, 5, 8) and any(2.0 < g < 45.0 for g in gaps))
                  or (typ == 1 and any(-20.0 < g < -2.0 for g in gaps)) or (typ == 7 and any(abs(g) < 6.0 for g in gaps))
                  or typ in (6, 9, 10))
        if useful:
            r += W["aim"]; st["good_uses"] += 1
    if n1 > n0:
        r += W["pick"]; st["picks"] += 1
    if k1["energy"] > k0["energy"] + 0.5:
        r += W["pick"]; st["picks"] += 1
    if act["nitro"] and k1["energy"] < k0["energy"] - 1e-3 and v1 > 10 and on_road:
        r += W["nitro"]; st["nitro_steps"] += 1
    if act["drift"] and abs(act["steer"]) > 0.35 and v1 > 10 and on_road and (W["rank"] == 0.0 or k1.get("skeed_factor", 1.0) > 1.01):     # derrape util: en curva, rapido y en pista
        r += W["drift"]; st["drift_steps"] += 1
    r += W["lap"] * max(k1["finished_laps"] - k0["finished_laps"], 0)
    if k1["has_finished_race"] and not k0["has_finished_race"]:
        n = len(s1["karts"])                # premio por puesto en la misma escala con 8 o 20 karts
        r += W["finish"] + W["place"] * (n - k1["position"]) * 7.0 / max(n - 1, 1)
    if act["rescue"]:
        st["rescues"] += 1
    return float(r + extra_reward(s0, s1, act, ctx, raw))


def heading(kart, origin):
    forward = plane(kart["front"]) - origin
    return forward / max(float(np.linalg.norm(forward)), 1e-9)


def traffic_reward(s0, s1, k0, k1, ctx, can_maneuver):
    """Mide desplazamiento lateral real, proximidad y rebases por un lado."""
    loc0, loc1 = plane(k0["location"]), plane(k1["location"])
    forward = heading(k0, loc0)
    side = np.array([-forward[1], forward[0]])
    displacement = loc1 - loc0
    move_side = float(displacement @ side)
    previous_rivals = {kart["id"]: kart for kart in s0["karts"]}
    reach = float(np.clip(1.0 + 0.8 * k0["speed"], 8.0, 24.0))
    st = ctx["stats"]
    obstacles = []
    contacts = set()
    candidates = ctx.setdefault("pass_candidates", {})
    passed = ctx.setdefault("passed_lap", {})
    seen = set()
    r = 0.0

    for item in s0.get("items", ()):
        if item["type"] not in HAZARDS or abs(item["location"][1] - k0["location"][1]) > 2.5:
            continue
        relative = plane(item["location"]) - loc0
        ahead, lateral = float(relative @ forward), float(relative @ side)
        if 0.0 < ahead <= reach and abs(lateral) < 2.8:
            obstacles.append((ahead, lateral, 2.2))

    for rival in s1["karts"]:
        ident = rival["id"]
        if ident == 0 or rival["has_finished_race"]:
            continue
        relative = plane(rival["location"]) - loc1
        ahead, lateral = float(relative @ forward), float(relative @ side)
        same_level = abs(rival["location"][1] - k1["location"][1]) <= 2.5
        if not same_level or abs(ahead) > 24.0 or abs(lateral) > 8.0:
            continue
        seen.add(ident)
        # Aproximacion geometrica a contacto: la API no expone un evento de colision.
        if abs(ahead) < 1.9 and abs(lateral) < 1.25:
            contacts.add(ident)
        previous = previous_rivals.get(ident)
        if previous is not None:
            before = plane(previous["location"]) - loc0
            ahead_before, lateral_before = float(before @ forward), float(before @ side)
            if 0.0 < ahead_before <= reach and abs(lateral_before) < 2.9:
                obstacles.append((ahead_before, lateral_before, 2.3))

        gap = rival["overall_distance"] - k1["overall_distance"]
        if not can_maneuver or not W["pass_side"] or gap > 20.0:
            candidates.pop(ident, None)
            continue
        if 2.0 <= gap <= 18.0:
            candidates.setdefault(ident, 0)
        if ident not in candidates:
            continue
        if ident in contacts:
            candidates[ident] = -1
        elif candidates[ident] == 0 and abs(gap) <= 3.0 and abs(ahead) <= 3.0 and 1.7 <= abs(lateral) <= 4.5:
            candidates[ident] = 1
        if gap < -2.0:
            lap = int(k1.get("finished_laps", 0))
            if candidates.pop(ident) == 1 and passed.get(ident) != lap:
                passed[ident] = lap
                st["side_passes"] += 1
                r += W["pass_side"]

    for ident in candidates.keys() - seen:
        del candidates[ident]
    new_contacts = len(contacts - ctx.get("vehicle_contacts_active", set()))
    ctx["vehicle_contacts_active"] = contacts
    st["vehicle_contacts"] += new_contacts
    r -= W["vehicle_contact"] * new_contacts

    if obstacles and can_maneuver:
        ahead, lateral, clearance = min(obstacles, key=lambda item: item[0])
        before = min(abs(lateral), clearance)
        after = min(abs(lateral - move_side), clearance)
        delta = float(np.clip(after - before, -0.4, 0.4))
        st["lateral_clearance"] += delta
        r += W["avoid_side"] * delta
    blocked = any(ahead < 8.0 and abs(lateral) < 1.8 for ahead, lateral, _ in obstacles)
    return r, blocked


def extra_reward(s0, s1, act, ctx, raw) -> float:
    """Recompensas de puestos, objetos, atascos y conduccion agresiva."""
    k0, k1 = me(s0), me(s1)
    st, r = ctx["stats"], 0.0
    v1 = float(k1["speed"])
    # puestos: simetrico (ganar suma, perder resta), asi que ir y venir no acumula nada
    if abs(raw) <= 20.0 and not k1["has_finished_race"]:
        dp = int(k0["position"]) - int(k1["position"])
        if dp and abs(dp) <= 5:
            r += W["rank"] * dp; st["rank_gain"] += dp
    # golpe recibido: aparece paracaidas, yunque o bomba
    a0, a1 = int(k0.get("attachment", {}).get("type", 9)), int(k1.get("attachment", {}).get("type", 9))
    if a1 in BAD_ATTACH and a0 != a1:
        r -= W["hit"]; st["hits"] += 1
    # disparo acertado: el rival apuntado pierde mas de la mitad de su velocidad en los 3 s siguientes
    rivals = {o["id"]: o for o in s1["karts"] if o["id"] != 0}
    if k1["powerup"]["num"] < k0["powerup"]["num"] and act["fire"] and int(k0["powerup"]["type"]) in SHOTS:
        ahead = [(o["overall_distance"] - k1["overall_distance"], i) for i, o in rivals.items() if not o["has_finished_race"]]
        ahead = [x for x in ahead if 2.0 < x[0] < 45.0]
        if ahead:
            i = min(ahead)[1]
            ctx["shot"] = (i, ctx["steps"], float(rivals[i]["speed"]))
    shot = ctx.get("shot")
    if shot:
        i, t, v = shot
        if ctx["steps"] - t > 90 or i not in rivals:
            ctx["shot"] = None
        elif v > 8.0 and rivals[i]["speed"] < 0.5 * v:
            r += W["strike"]; st["strikes"] += 1; ctx["shot"] = None
    # esquivar: un platano o chicle que estaba en la trayectoria (6 a 14 m adelante) queda atras sin tocarlo
    threats = ctx.setdefault("threats", set())
    loc3 = np.asarray(k1["location"], dtype=np.float64)
    loc, h = plane(k1["location"]), plane(k1["front"]) - plane(k1["location"])
    h = h / (np.linalg.norm(h) + 1e-9)
    present = set()
    for it in s1.get("items", ()):
        if it["type"] not in HAZARDS or abs(it["location"][1] - loc3[1]) >= 4.0:
            continue
        q = np.asarray(it["location"], dtype=np.float64)
        key = (int(round(q[0])), int(round(q[2])))
        present.add(key)
        rel = plane(it["location"]) - loc
        fd, ld = float(rel @ h), float(abs(rel[0] * h[1] - rel[1] * h[0]))
        if 6.0 < fd < 14.0 and ld < 1.5 and v1 > 8.0:
            threats.add(key)
        elif key in threats and (fd < -1.0 or fd > 30.0 or ld > 20.0):
            threats.discard(key)
            if -8.0 < fd < -1.0 and ctx["steps"] - ctx["touched"].get(key, -999) > 90:
                r += W["dodge"]; st["dodges"] += 1
    threats.intersection_update(present)
    # salir de un atasco largo (mas de 2 s casi parado) volviendo a avanzar
    if ctx["stall_n"] > 60:
        ctx["was_stuck"] = True
    elif ctx.get("was_stuck") and v1 > 6.0:
        r += W["escape"]; st["escapes"] += 1; ctx["was_stuck"] = False

    traffic = W["avoid_side"] or W["vehicle_contact"] or W["pass_side"]
    if k1["has_finished_race"] or not (traffic or any(W[key] for key in ("slow", "noaccel", "seekbox", "chase", "threat"))):
        return r

    # El estado privilegiado no expone la animacion de rescate. Suelta la
    # pausa al recuperar velocidad, con un limite de 90 pasos de politica.
    v0 = float(k0["speed"])
    jumping = bool(k0.get("jumping") or k1.get("jumping"))
    if act["rescue"]:
        ctx["rescue_until"] = ctx["steps"] + 90
    elif v0 > 3.0 and v1 > 3.0 and not jumping and abs(raw) <= 20.0:
        ctx.pop("rescue_until", None)
    rescuing = ctx["steps"] < ctx.get("rescue_until", 0)
    racing = s1.get("phase") in ("GO_PHASE", "MUSIC_PHASE", "RACE_PHASE")
    if racing and not rescuing and (W["slow"] or W["noaccel"]):
        if ctx.get("moved") or max(v0, v1) > 3.0 or 0.01 < abs(raw) <= 20.0:
            ctx["aggressive_moved"] = True
    if racing and not rescuing and (ctx.get("aggressive_moved") or ctx["steps"] > 90):
        if W["slow"] and v1 < 18.0:
            r -= W["slow"] * float(np.clip((18.0 - v1) / 18.0, 0.0, 1.0))
            st["slow_steps"] += 1
        if W["noaccel"] and v1 < 20.0 and (act["acceleration"] < 0.5 or (act["brake"] and not act["drift"])):
            r -= W["noaccel"]
            st["noaccel_steps"] += 1

    continuous = racing and not (jumping or rescuing) and abs(raw) <= 20.0 and math.dist(loc3, k0["location"]) <= 20.0
    stays_on_road = k0.get("is_on_road", True) and k1.get("is_on_road", True)
    can_maneuver = continuous and stays_on_road and raw > 0.0 and v1 > 3.0
    blocked = False
    if traffic:
        if continuous:
            traffic_value, blocked = traffic_reward(s0, s1, k0, k1, ctx, can_maneuver)
            r += traffic_value
        else:
            ctx.pop("pass_candidates", None)
            ctx.pop("vehicle_contacts_active", None)

    n0, n1 = k0["powerup"]["num"], k1["powerup"]["num"]
    seeks_box = W["seekbox"] and n0 == n1 == 0 and can_maneuver and not blocked
    typ = k1["powerup"]["type"]
    chases = (W["chase"] and n0 > 0 and n1 > 0 and typ in SHOTS and typ == k0["powerup"]["type"]
              and not act["fire"] and can_maneuver and not blocked)
    avoids_threat = W["threat"] and continuous and v1 > 5.0
    if not (seeks_box or chases or avoids_threat):
        return r

    h = heading(k1, loc)
    if seeks_box or chases:
        loc0 = plane(k0["location"])
        h0 = heading(k0, loc0)

    if seeks_box:
        def nearest_box(state, kart, origin, forward):
            candidates = []
            for it in state.get("items", ()):
                if it["type"] not in BOXES:
                    continue
                q = it["location"]
                dy = q[1] - kart["location"][1]
                rel = plane(q) - origin
                fd = float(rel @ forward)
                lateral = abs(rel[0] * forward[1] - rel[1] * forward[0])
                if abs(dy) <= 2.5 and 0.0 <= fd <= 24.0 and lateral < 6.0:
                    distance = math.sqrt(float(rel @ rel) + dy * dy)
                    candidates.append((distance, tuple(float(x) for x in q)))
            return min(candidates, default=None)

        # Exige el mismo objetivo en ambos extremos para que el cambio sea simetrico.
        box0, box1 = nearest_box(s0, k0, loc0, h0), nearest_box(s1, k1, loc, h)
        if box0 is not None and box1 is not None and box0[1] == box1[1]:
            side = np.array([-h0[1], h0[0]])
            target = plane(box0[1])
            align = abs(float((target - loc0) @ side)) - abs(float((target - loc) @ side))
            # Prioriza moverse hacia la linea de la caja frente a avanzar recto.
            delta = float(np.clip(align + 0.25 * (box0[0] - box1[0]), -0.65, 0.65))
            r += W["seekbox"] * delta
            st["box_seek"] += delta

    if chases:
        def chase_target(state, kart, origin, forward):
            ahead = []
            for rival in state["karts"]:
                gap = rival["overall_distance"] - kart["overall_distance"]
                if (rival["id"] != 0 and not rival["has_finished_race"] and 6.0 <= gap <= 24.0
                        and abs(rival["location"][1] - kart["location"][1]) <= 2.5):
                    relative = plane(rival["location"]) - origin
                    if 4.0 <= float(relative @ forward) <= 24.0:
                        ahead.append((gap, rival["id"], rival))
            if not ahead:
                return None
            gap, rival_id, rival = min(ahead)
            rel = plane(rival["location"]) - origin
            lateral = abs(rel[0] * forward[1] - rel[1] * forward[0])
            return rival_id, -float(lateral) - 0.05 * gap

        target0, target1 = chase_target(s0, k0, loc0, h0), chase_target(s1, k1, loc, h)
        if target0 is not None and target1 is not None and target0[0] == target1[0]:
            delta = float(np.clip(target1[1] - target0[1], -1.0, 1.0))
            r += W["chase"] * delta
            st["chase_sum"] += delta

    if avoids_threat:
        closest = None
        for it in s1.get("items", ()):
            if it["type"] not in HAZARDS or abs(it["location"][1] - loc3[1]) > 4.0:
                continue
            rel = plane(it["location"]) - loc
            fd = float(rel @ h)
            lateral = abs(rel[0] * h[1] - rel[1] * h[0])
            if 1.0 <= fd <= 8.0 and lateral < 1.2:
                closest = fd if closest is None else min(closest, fd)
        if closest is not None:
            r -= W["threat"] * (9.0 - closest) / 8.0
            st["threat_steps"] += 1
    return r


def skip_intermediate_render(env):
    """Entrenamiento mas rapido: el motor solo dibuja la imagen del ULTIMO subpaso de cada decision (la unica que ve el
    modelo). La fisica avanza igual. Medido: 20 a 45 % menos por decision; diferencia media de pixel ~0.5 de 255 (la
    variacion natural entre dos corridas identicas es 0.2 a 0.4). La evaluacion oficial (fuera del RL) no cambia."""
    engine, multi = env.multi.engine, env.multi
    original_step, original_multi = engine.step, multi.step
    n, last = [0], [None]

    def step(actions, render=True):
        n[0] += 1
        snap = original_step(actions, render=(n[0] >= env.settings.action_repeat or last[0] is None))
        if snap["rgb"]:
            last[0] = snap["rgb"]
        else:
            snap["rgb"] = last[0]      # si el episodio acaba en el primer subpaso, el RL no usa esta imagen
        return snap

    def multi_step(actions):
        n[0] = 0                       # el contador se reinicia en cada decision (tambien tras un final anticipado)
        return original_multi(actions)

    engine.step, multi.step = step, multi_step
    return env


def curriculum_stage(path):
    """Entrenamiento progresivo por rendimiento: plan vigente como dict con etapa,
    karts, dificultad, meta (karts, dificultad), fraccion_meta y fraccion_panel; None si no hay archivo o es invalido
    (entonces se entrena con la configuracion de competencia del --config)."""
    import json
    try:
        plan = json.loads(Path(path).read_text(encoding="utf-8"))
        index = int(plan["etapa"])
        karts, difficulty = (int(v) for v in plan["etapas"][index])
        goal = tuple(int(v) for v in plan["meta"])
        for n, d in ((karts, difficulty), goal):
            if not (2 <= n <= 20 and d in (0, 1, 2)):
                return None
        return dict(etapa=index, karts=karts, dificultad=difficulty, meta=goal,
                    fraccion_meta=float(plan.get("fraccion_meta", 0.25)),
                    fraccion_panel=float(plan.get("fraccion_panel", 0.0)))
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None


def worker(conn, config, seed, train_seconds, train_laps, eval_seconds, opts=None):
    """Un simulador. Ordenes: ('step', accion) | ('eval', (pista, semilla)) | ('train', None) | ('close', None).
    En entrenamiento el episodio se reinicia solo; en evaluacion el trabajador espera la siguiente orden al terminar."""
    if (opts or {}).get("obs") == "actionnet":
        from downsample_np import downsample_n2   # sin PyTorch en los simuladores
        resize = opts.get("resize", "mean")
        def downsample(rgb):
            return downsample_n2(rgb, resize)
    else:
        from model import downsample
    from stk_agent.config import RaceSettings
    from stk_agent.dataset import DRIVING_PHASES
    from stk_agent.env import TrainingEnv
    from teacher import NOOP

    settings = RaceSettings.load(config).updated(max_seconds=float(max(train_seconds, eval_seconds) + 30), laps=train_laps)
    rng = random.Random(seed)
    tracks = list(TRACKS)
    opts = opts or {}
    W.update(opts.get("reward", {}))          # cada proceso tiene su copia del modulo
    hard, hard_frac = list(opts.get("hard_tracks", [])), float(opts.get("hard_frac", 0.0))
    cache: dict = {}
    def make_env():
        env = TrainingEnv(settings, None, True)
        return skip_intermediate_render(env) if opts.get("fast_render") else env

    box = {"env": make_env(), "state": None, "ctx": None, "info": None, "mode": "train", "teacher": None}
    guided = bool(opts.get("teacher"))
    if guided:     # ejemplos en vivo del profesor privilegiado (el mismo que genero los datasets), solo para entrenar
        import json as _json
        from teacher import Teacher, TeacherParams
        best = ROOT / "racing" / "tuning" / "best.json"
        tparams = _json.loads(best.read_text(encoding="utf-8")) if best.exists() else {}

    def demo(state):
        """[volante, acelerar, freno, nitro, derrape, objeto, valido]. Casi parado no vale: depende de temporizadores."""
        if not guided or box["teacher"] is None:
            return np.zeros(7, np.float32)
        a, _ = box["teacher"].act(state)
        valid = float(abs(me(state)["speed"]) >= 2.0)
        return np.array([a["steer"], a["acceleration"], a["brake"], a["nitro"], a["drift"], a["fire"], valid], np.float32)

    def obs_img(rgb):
        """Imagen que ve el modelo; al entrenar, con la variacion de color/luz del episodio (generalizar a mapas nuevos)."""
        small = downsample(rgb)
        panel = box.get("panel")
        if panel is not None:     # panel negro que el juego superpone abajo a la derecha con 3 agentes en la carrera
            small = small.copy()
            small[-panel.shape[0]:, -panel.shape[1]:] = panel
        aug = box.get("aug")
        if aug is None:
            return small
        gain, bias, contrast = aug
        x = ((small.astype(np.float32) - 128.0) * contrast + 128.0 + bias) * gain
        return np.clip(x, 0, 255).astype(np.uint8)

    def new_episode(mode, spec=None):
        for attempt in range(6):
            pool = hard if (hard and rng.random() < hard_frac) else tracks
            track, s = (spec[0], spec[1]) if spec else (rng.choice(pool), rng.randrange(2 ** 31 - 1))
            reverse = bool(spec[2]) if spec and len(spec) > 2 else (not spec and rng.random() < float(opts.get("reverse_frac", 0.0)))
            if mode == "eval":
                laps = int(opts.get("eval_laps", 1))
            else:
                laps = 1 if (track == "volcano_island" and not opts.get("all_laps")) else train_laps
            # rivales: la evaluacion siempre con la configuracion de competencia; al entrenar, segun la etapa vigente
            karts, difficulty = settings.num_karts, settings.difficulty
            stage = curriculum_stage(opts.get("curriculo", ROOT / "autonomy" / "curriculo.json")) if mode == "train" else None
            if stage:
                karts, difficulty = (stage["meta"] if rng.random() < stage["fraccion_meta"]
                                     else (stage["karts"], stage["dificultad"]))
            box["panel"] = None
            if stage and rng.random() < stage["fraccion_panel"]:
                try:
                    box["panel"] = np.load(ROOT / "autonomy" / "panel3.npy")
                except (OSError, ValueError):
                    pass
            try:
                env = box["env"]
                env.multi.settings = env.multi.settings.updated(num_karts=karts, difficulty=difficulty)
                rgb, info = env.reset(seed=s, options={"track": track, "laps": laps, "reverse": reverse})
                state, g = info["privileged"], 0
                while state["phase"] not in DRIVING_PHASES and g < 2000:
                    rgb, _, _, _, info = box["env"].step(NOOP)
                    state, g = info["privileged"], g + 1
                if (track, reverse) not in cache:
                    cache[(track, reverse)] = TrackInfo(box["env"].track)
                break
            except Exception as e:
                print(f"[aviso] reset fallo en {track}: {e}", flush=True)
                try:
                    box["env"].close()
                except Exception:
                    pass
                box["env"] = make_env()
        else:
            raise RuntimeError("el simulador no arranca")
        episode_stage = None
        if stage:
            episode_stage = (stage["etapa"], len(state["karts"]), box["env"].multi.settings.difficulty,
                             int(box["panel"] is not None))
            if box.get("stage") != stage["etapa"]:       # aviso una vez por etapa y simulador, con lo que hay en pista
                box["stage"] = stage["etapa"]
                print(f"[curriculo] etapa {stage['etapa']}: {stage['karts']} karts dificultad {stage['dificultad']} | esta "
                      f"carrera: {episode_stage[1]} karts dificultad {episode_stage[2]}", flush=True)
        seconds = eval_seconds if mode == "eval" else train_seconds
        k = me(state)
        box.update(state=state, info=cache[(track, reverse)], mode=mode, ctx=dict(
            track=track, laps=laps, steps=0, max_steps=int(seconds * 30), slow=0, moved=False, stall_n=0, neg_n=0,
            hold_n=0, prev_steer=0.0, idx=None, touched={}, ret=0.0, dist=0.0,
            stats=defaultdict(float), etapa=episode_stage, inicio=int(time.time())))
        box["aug"] = None
        if mode == "train" and opts.get("augment") and rng.random() < 0.8:
            box["aug"] = (np.array([rng.uniform(0.8, 1.2) for _ in range(3)], np.float32), rng.uniform(-22.0, 22.0), rng.uniform(0.75, 1.25))
        if guided:
            box["teacher"] = Teacher(box["info"].rl, TeacherParams(**tparams), rng=np.random.default_rng(s))
        return dict(small=obs_img(rgb), cf=critic_obs(state, box["info"], box["ctx"]), demo=demo(state))

    conn.send(new_episode("train"))
    while True:
        try:
            cmd, arg = conn.recv()
        except (EOFError, OSError):
            break
        if cmd == "close":
            break
        if cmd in ("eval", "train"):
            conn.send(new_episode(cmd, arg))
            continue
        try:
            ctx, s0 = box["ctx"], box["state"]
            t_ini = time.perf_counter()
            rgb, _, term, trunc, info = box["env"].step(arg)
            t_motor = time.perf_counter() - t_ini
            s1 = info["privileged"]
            box["state"] = s1
            k1 = me(s1)
            ctx["steps"] += 1
            r = reward_step(s0, s1, arg, ctx)
            ctx["ret"] += r
            ctx["moved"] = ctx["moved"] or k1["speed"] > 3.0
            ctx["slow"] = ctx["slow"] + 1 if abs(k1["speed"]) < 1.0 else 0
            patience = 300 if box["mode"] == "eval" else int(opts.get("patience", 90))   # pasos parado antes de cortar el episodio
            stuck = (ctx["moved"] and ctx["slow"] >= patience) or (ctx["steps"] > 300 and not ctx["moved"])
            if stuck:
                r -= W["stuck"]
            finished = bool(k1["has_finished_race"])
            timeup = ctx["steps"] >= ctx["max_steps"] or bool(trunc)
            done = bool(term or finished or stuck or timeup)
            msg = dict(r=r, done=done, trunc=bool(done and not (term or finished or stuck)), ep=None)
            msg["cf"] = critic_obs(s1, box["info"], ctx)
            msg["small"] = obs_img(rgb)
            msg["demo"] = demo(s1)
            if done:
                msg["cf_final"] = msg["cf"]
                msg["ep"] = dict(track=ctx["track"], ret=ctx["ret"], steps=ctx["steps"], finished=finished,
                                 stuck=bool(stuck), pos=int(k1["position"]),
                                 distance=float(ctx["dist"]), **dict(ctx["stats"]))
                if box["mode"] == "train" and ctx.get("etapa"):  
                    e, n, d, p = ctx["etapa"]
                    print(f"[ep] etapa={e} karts={n} dif={d} panel={p} puesto={int(k1['position'])} fin={int(finished)} "
                          f"pista={ctx['track']} t0={ctx['inicio']}", flush=True)
                if box["mode"] == "train":
                    nxt = new_episode("train")
                    msg["small"], msg["cf"], msg["demo"] = nxt["small"], nxt["cf"], nxt["demo"]
            msg["tm"] = (t_motor, time.perf_counter() - t_ini)   # medicion: motor y paso completo del simulador (s)
            conn.send(msg)
        except Exception as e:   # caida del motor: reiniciar y cerrar el episodio de forma neutra
            print(f"[aviso] simulador reiniciado: {e}", flush=True)
            try:
                box["env"].close()
            except Exception:
                pass
            box["env"] = make_env()
            mode = box["mode"]
            nxt = new_episode("train")
            conn.send(dict(r=0.0, done=True, trunc=False, ep=None, crashed=mode, cf_final=nxt["cf"], **nxt))
    try:
        box["env"].close()
    except Exception:
        pass
