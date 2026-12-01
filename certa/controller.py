"""Measured convergence prediction and risk-aware CPAR action selection."""

from collections import defaultdict, deque
from dataclasses import dataclass
from math import isfinite, log

import numpy as np


@dataclass
class Policy:
    window: int = 8
    dwell: int = 3
    cooldown: int = 2
    retries: int = 3
    hysteresis: float = 0.15
    uncertainty: float = 0.25
    switch_penalty: float = 0.1
    failure_penalty: float = 0.4


class Controller:
    def __init__(self, policy=None):
        self.policy = policy or Policy()
        self.samples = deque(maxlen=self.policy.window)
        self.costs = {}
        self.gains = {}
        self.failures = defaultdict(int)
        self.trials = defaultdict(int)
        self.last_switch = -100
        self.batch = 0

    def observe(self, iteration, merit, elapsed, improvement=None, action="continue"):
        self.batch += 1
        self.samples.append((iteration, merit))
        if action != "selective":
            self.costs[action] = 0.65 * self.costs.get(action, elapsed) + 0.35 * elapsed
        if action != "selective" and improvement is not None:
            self.gains[action] = 0.65 * self.gains.get(action, improvement) + 0.35 * improvement
            self.failures[action] += int(improvement <= 0)

    def record_refinement(self, before, after, seconds, accepted):
        action = "selective"
        self.costs[action] = 0.65 * self.costs.get(action, seconds) + 0.35 * seconds
        gain = log(max(before, 1e-12) / max(after, 1e-12)) if accepted else 0
        self.gains[action] = 0.65 * self.gains.get(action, gain) + 0.35 * gain
        self.failures[action] += int(not accepted)

    def predict(self):
        samples = [(i, log(max(m, 1e-12))) for i, m in self.samples if isfinite(m)]
        if len(samples) < 4:
            return 0.0, 0.0
        iterations, values = np.asarray(samples).T
        steps = iterations - iterations.mean()
        variation = values - values.mean()
        denom = steps @ steps
        if denom == 0:
            return 0.0, 0.0
        slope = (steps @ variation) / denom
        explained = 1 - np.sum((variation - steps * slope) ** 2) / max(variation @ variation, 1e-18)
        return float(-slope), float(max(0, min(1, explained)))

    def choose(self, *, merit, batch_size, remaining, precision, graph, precision_enabled,
               recovery, rounding_signal, elapsed_batch, backend):
        rate, confidence = self.predict()
        policy = self.policy
        baseline = max(self.costs.get("continue", elapsed_batch), 1e-9)
        log_merit = max(0.0, log(max(merit, 1e-12)))
        progressing = confidence >= 0.45 and rate * batch_size >= 0.015
        horizon = max(1, log_merit / (rate * batch_size)) if progressing else 24
        estimates = {"continue": {"seconds": baseline * horizon, "score": baseline * horizon,
                                  "eligible": True, "reason": f"Continue {backend} PDHG"}}
        stalled = self.batch >= 4 and not progressing
        allowed = {
            "selective": (graph and (stalled or merit < 150), 1.3, 0.55),
            "full": (stalled and (self.trials["selective"] > 0 or not graph), 2.1, 0.45),
            "escalate": (precision_enabled and precision == "fp32" and
                         (rounding_signal or (stalled and self.batch >= 6) or merit < 50), 1.5, 0.3),
            "restart": (recovery and stalled and self.batch >= 6, 1.15, 0.35),
        }
        for action, (eligible, multiplier, risk) in allowed.items():
            direct = self.costs.get(action, baseline * multiplier)
            gain = self.gains.get(action)
            future = max(1, log_merit / max(gain, 0.1)) if gain and gain > 0 else (4 + risk * 7)
            projected = direct + baseline * future
            score = projected * (1 + policy.uncertainty * (1 - confidence) + policy.failure_penalty * risk)
            score += policy.switch_penalty * baseline
            reasons = []
            if not eligible:
                reasons.append("Numerical trigger or feature eligibility not met")
            if self.batch < policy.dwell or self.batch - self.last_switch <= policy.cooldown:
                reasons.append("Dwell or cooldown")
            if max(self.trials[action], self.failures[action]) >= policy.retries:
                reasons.append("Retry limit")
            if direct > remaining:
                reasons.append("Insufficient remaining time")
            if score >= estimates["continue"]["score"] * (1 - policy.hysteresis):
                reasons.append("Predicted gain below hysteresis")
            estimates[action] = {"seconds": projected, "score": score, "eligible": not reasons,
                                 "reason": "; ".join(reasons) or "Passes numerical, cost and budget conditions"}
        selected = min((a for a in estimates if estimates[a]["eligible"]), key=lambda a: estimates[a]["score"])
        for action, estimate in estimates.items():
            if action != selected and estimate["eligible"]:
                estimate["reason"] += "; another eligible action had a lower score"
        if selected != "continue":
            self.trials[selected] += 1
            self.last_switch = self.batch
        return {"action": selected, "reason": estimates[selected]["reason"], "estimates": estimates,
                "convergence_rate": rate, "confidence": confidence, "stagnation": stalled}

