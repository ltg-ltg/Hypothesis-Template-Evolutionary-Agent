"""적응형 정책 (G).

G1 TaskBandit: 맥락(계통이 개선 중 / 정체)별 톰슨 샘플링으로 자식 자리의 행동을 고른다.
"""
from __future__ import annotations

import numpy as np

from ..config import load_yaml

ACTIONS = ("mutate", "crossover", "inject")


class TaskBandit:
    def __init__(self, rng: np.random.Generator, cfg: dict | None = None):
        cfg = cfg or load_yaml("adaptive.yaml")["task_selection"]
        self.rng = rng
        self.window = int(cfg["improve_window"])
        self.ab = {ctx: {a: list(map(float, ab)) for a, ab in cfg["priors"][ctx].items()} for ctx in cfg["priors"]}
        self.history: list[dict] = []

    def choose(self, ctx: str, allowed: tuple[str, ...] = ACTIONS) -> str:
        draws = {a: self.rng.beta(*self.ab[ctx][a]) for a in allowed}
        return max(draws, key=draws.get)

    def update(self, ctx: str, action: str, success: bool) -> None:
        self.ab[ctx][action][0 if success else 1] += 1.0
        self.history.append({"ctx": ctx, "action": action, "success": bool(success)})

    def posterior_means(self) -> dict:
        return {ctx: {a: round(ab[0] / (ab[0] + ab[1]), 3) for a, ab in acts.items()} for ctx, acts in self.ab.items()}


def lineage_context(lineage_best: dict[int, list[float]], lineage: int, window: int) -> str:
    """lineage_best[L] = 라운드마다 기록한 계통 L의 최고 점수. 최근 window 라운드 안에 올랐으면 improving."""
    h = lineage_best.get(lineage, [])
    if len(h) <= window:
        return "improving"                    # 새 계통은 개선 중으로 본다
    return "improving" if h[-1] > h[-1 - window] else "stagnant"


def reward(child_score: float, ref: float) -> bool:
    if child_score != child_score:            # NaN
        return False
    if ref != ref or ref == -np.inf:
        return True
    return child_score > ref
