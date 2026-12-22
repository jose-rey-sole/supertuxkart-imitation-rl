"""Agente de entrega: un solo modelo, solo usa la imagen RGB. act(rgb) -> Action con los siete controles."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from actionnet import RescueRule, load_actionnet  # noqa: E402


class Agent:
    def __init__(self, config: dict):
        device = config.get("device", "cuda")
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)
        weights = Path(config["checkpoint"])
        if not weights.is_absolute():
            weights = Path(__file__).resolve().parent / weights
        checkpoint = torch.load(weights, map_location=self.device, weights_only=True)
        self.net = load_actionnet(checkpoint, self.device).eval()
        self.history = self.net.new_history()
        # rescate: solo si el modelo lo pide 3 decisiones seguidas, ya en movimiento, y con espera entre pedidos
        self.rescue_rule = RescueRule(0.7, 3, 20, 60)

    def reset(self):
        self.history.reset()
        self.rescue_rule.reset()

    @torch.no_grad()
    def act(self, rgb):
        from stk_agent import Action

        self.history.add(self.net.downsample(rgb))
        window = self.history.window()
        inputs = torch.from_numpy(window)[None].to(self.device)
        out = self.net.act_logits(self.net(inputs)["act"][0, -1].float()).cpu()
        p = torch.sigmoid(out[1:]).numpy()           # acelerar, freno, nitro, derrape, objeto, rescate
        return Action(steer=max(-1.0, min(1.0, float(torch.tanh(out[0])))), acceleration=float(p[0]),
                      brake=bool(p[1] > 0.5), nitro=bool(p[2] > 0.5), drift=bool(p[3] > 0.5), fire=bool(p[4] > 0.5),
                      rescue=self.rescue_rule.update(float(p[5]), window))

    def close(self):
        pass
