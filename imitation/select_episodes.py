"""Seleccion de episodios para entrenar: mejores puestos, cupo por pista y pistas de test reservadas.

Compartida por tools/ingest_zips.py (que episodios extraer) y build_dataset.py (que episodios entran al dataset),
para que ambos apliquen exactamente la misma regla.

Regla: de los episodios validos (humano, terminado, dificultad 2, 8 karts, 30 Hz, no pista de test), por pista se
quedan todos los de puesto <= max_pos; si hay menos de min_per_track se completan con los mejores restantes; si hay
mas de max_per_track se conservan los mejores (por puesto y luego tiempo de llegada).
"""
from __future__ import annotations

import collections


def valid(e: dict) -> tuple[bool, str]:
    """e: dict con source, finished, difficulty, num_karts, policy_hz, width, height, track. -> (ok, motivo)."""
    if e.get("source") != "human":
        return False, "no humano"
    if not e.get("finished"):
        return False, "no termino la carrera"
    if e.get("policy_hz") not in (30, None):
        return False, f"policy_hz={e.get('policy_hz')} (se requiere 30)"
    if (e.get("width"), e.get("height")) not in ((640, 360), (None, None)):
        return False, "resolucion distinta de 640x360"
    if e.get("difficulty") not in (2, None):
        return False, f"dificultad {e.get('difficulty')} (se usa 2)"
    if e.get("num_karts") not in (8, None):
        return False, f"num_karts={e.get('num_karts')} (se usan 8)"
    if not e.get("track") or e.get("track") == "random":
        return False, "pista sin resolver"
    return True, ""


def rank_key(e: dict):
    return (e.get("position") or 99, e.get("finish_time") or 1e9)


def select(eps: list[dict], test_tracks=(), max_pos=3, min_per_track=8, max_per_track=25) -> dict[str, str]:
    """eps: lista de dicts con 'id' + campos de valid(). -> {id: motivo_de_decision} (solo los elegidos tienen 'elegido')."""
    decision: dict[str, str] = {}
    by_track = collections.defaultdict(list)
    for e in eps:
        ok, why = valid(e)
        if not ok:
            decision[e["id"]] = why
        elif e["track"] in test_tracks:
            decision[e["id"]] = "pista reservada para test"
        else:
            by_track[e["track"]].append(e)
    for track, lst in by_track.items():
        lst.sort(key=rank_key)
        top = [e for e in lst if (e.get("position") or 99) <= max_pos]
        take = top if len(top) >= min_per_track else lst[:min_per_track]
        take = take[:max_per_track]
        chosen = {e["id"] for e in take}
        for e in lst:
            decision[e["id"]] = "elegido" if e["id"] in chosen else (
                "cupo por pista" if (e.get("position") or 99) <= max_pos else f"puesto {e.get('position')} > {max_pos}")
    return decision
