"""Agente exportable de MarioCar-F (entry de agent.json): act(rgb) -> Action, solo RGB."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import History, downsample, load_fusion  # noqa: E402


class Agent:
    def __init__(self, config: dict):
        device = config.get("device", "cpu")
        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)
        # Un modelo ("checkpoint") o un ensamble ("checkpoints": lista): se promedian las salidas (steer pre-tanh y logits).
        paths = config.get("checkpoints") or [config["checkpoint"]]
        self.nets = [load_fusion(p, self.device).eval() for p in paths]
        self.net = self.nets[0]
        if "resize" in config and hasattr(self.net, "resize"):
            self.net.resize = config["resize"]
        self.accel_threshold = float(config.get("accel_threshold", 0.4))
        self.brake_cancels_accel = bool(config.get("brake_cancels_accel", False))  # frenar/dar reversa anula el acelerador
        self.thr = {k: float(config.get(f"{k}_threshold", 0.5)) for k in ("brake", "nitro", "drift", "fire")}
        self.hist = self.net.new_history()
        self.is_n2 = getattr(self.net, "arch", "") == "actionnet"
        self.rescue_rule = None
        if self.is_n2:   # decision de rescate como el agente original de N2
            from actionnet import RescueRule
            th = config.get("th", {})
            self.rescue_rule = RescueRule(float(th.get("rescue", 0.7)), int(th.get("rescue_k", 3)),
                                          int(th.get("moved_min", 20)), int(th.get("cooldown", 60)))
        self.guard = None
        if config.get("unstuck", not self.is_n2):
            from unstuck import UnstuckGuard
            sp = float(config.get("unstuck_speed_thresh", 1.0)) if config.get("unstuck_speed", True) else 0.0
            self.guard = UnstuckGuard(thresh=float(config.get("unstuck_thresh", 4.0)), speed_thresh=sp,
                                      speed_window=int(config.get("unstuck_speed_window", 60)),
                                      rescue_cooldown=int(config.get("rescue_cooldown", 150)))
        self.recoveries = 0

    def reset(self):
        self.hist.reset()
        if self.rescue_rule is not None:
            self.rescue_rule.reset()
        if self.guard is not None:
            self.guard.reset()

    @torch.no_grad()
    def act(self, rgb):
        from stk_agent import Action

        self.hist.add(self.net.downsample(rgb))
        window = self.hist.window()
        w = torch.from_numpy(window)[None].to(self.device)
        res = [n(w) for n in self.nets]
        out = torch.stack([n.act_logits(r["act"][0, -1].float()) for n, r in zip(self.nets, res)]).mean(0).cpu()
        if self.guard is not None:
            pred_v = (float(torch.stack([r["aux"][0, -1, 0].float() for r in res]).mean()) * 30.0
                      if all("aux" in r for r in res) else None)   # velocidad predicha (m/s); N2 no la estima
            override = self.guard.update(downsample(rgb), pred_v)
            if override is not None:
                self.recoveries += 1
                return Action(nitro=False, drift=False, fire=False, **override)
        p = torch.sigmoid(out[1:]).numpy()  # accel, brake, nitro, drift, fire, rescue (prior ya corregido)
        brake = bool(p[1] > self.thr["brake"])
        if self.net.accel_continuous:
            accel = float(p[0])
        else:
            accel = 1.0 if p[0] > self.accel_threshold else 0.0
        if brake and self.brake_cancels_accel:
            accel = 0.0
        return Action(
            steer=max(-1.0, min(1.0, float(torch.tanh(out[0])))),
            acceleration=accel,
            brake=brake, nitro=bool(p[2] > self.thr["nitro"]), drift=bool(p[3] > self.thr["drift"]),
            fire=bool(p[4] > self.thr["fire"]),
            rescue=self.rescue_rule.update(float(p[5]), window) if self.rescue_rule else bool(p[5] > 0.5),
        )

    def close(self):
        pass
