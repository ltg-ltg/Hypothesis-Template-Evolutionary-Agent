"""G2 실패 원인 기반 재계획: 부모의 실패 유형에 따라 행동과 변이 단계를 고정하고, 자식이 그 규칙을 지켰는지 검사한다.

규칙은 config/adaptive.yaml의 replan. 규칙이 없는 유형(weak·pass)은 G1과 같다.
"""
from __future__ import annotations

from ..config import load_yaml
from ..expr.grammar import Template
from ..expr.nodes import ExprError
from .hypothesis import Hypothesis

SMOOTH_OPS = ("ts_mean", "ts_decay", "ts_sum")


def _n_smooth(t: Template) -> int:
    return sum(1 for n in t.expr.walk() if n.op in SMOOTH_OPS)


def _min_window(t: Template) -> int:
    ws = [n.window for n in t.expr.walk() if n.window is not None]
    ws += [min(s.allowed) for s in t.slots.values() if s.kind == "window"]
    return min(ws, default=0)


def _check(kind: str, parent: dict, h: Hypothesis, t: Template) -> None:
    pt, ph = parent["template"], parent["hypothesis"]
    if kind == "hypothesis_changed":
        if h.direction == ph.direction and h.mechanism == ph.mechanism and h.statement == ph.statement:
            raise ExprError("부호 불일치 재계획: 가설의 방향이나 메커니즘을 바꿔야 한다")
    elif kind == "smoother":
        if not (_n_smooth(t) > _n_smooth(pt) or _min_window(t) > _min_window(pt)):
            raise ExprError(f"회전율 재계획: 평활 연산({', '.join(SMOOTH_OPS)})을 더하거나 가장 짧은 윈도우"
                            f"(부모 {_min_window(pt)})를 늘려야 한다")
    elif kind == "simpler":
        if t.expr.n_nodes >= pt.expr.n_nodes:
            raise ExprError(f"과적합 재계획: 노드 수를 부모({pt.expr.n_nodes})보다 줄여야 한다 (지금 {t.expr.n_nodes})")
    elif kind == "narrower":
        if t.n_combinations() >= pt.n_combinations():
            raise ExprError(f"슬롯 불안정 재계획: 슬롯 조합 수를 부모({pt.n_combinations()})보다 줄여야 한다 "
                            f"(지금 {t.n_combinations()}). 성과가 좋은 채우기 쪽 값을 남겨라")
    elif kind:
        raise ValueError(kind)


def can_narrow(t: Template, min_combinations: int) -> bool:
    """슬롯 하나에서 값을 하나 빼도 조합 수가 하한 이상인가."""
    n = t.n_combinations()
    return any(len(s.allowed) >= 2 and n // len(s.allowed) * (len(s.allowed) - 1) >= min_combinations
               for s in t.slots.values())


class Replanner:
    def __init__(self, cfg: dict | None = None):
        self.rules = cfg if cfg is not None else load_yaml("adaptive.yaml")["replan"]
        self.log: list[dict] = []

    def rule(self, failure: str) -> dict:
        return self.rules.get(failure) or {}

    def action(self, failure: str, multi_lineage: bool) -> str:
        """밴딧이 변이를 골랐을 때 실제로 할 행동."""
        a = self.rule(failure).get("action", "mutate")
        if a == "crossover" and not multi_lineage:
            return "inject"
        return a

    def mutation_rule(self, failure: str, parent: dict | None = None, min_combinations: int | None = None
                      ) -> tuple[tuple[str, ...] | None, callable | None, str]:
        """(허용 target, 자식 검사 함수(parent, h, t), 프롬프트 지시문). 규칙이 없으면 (None, None, "").
        parent·min_combinations를 주면 (G3) 지킬 수 없는 '줄이기' 검사를 뺀다: 슬롯 값을 하나 빼면 조합 하한 밑."""
        r = self.rule(failure)
        if r.get("action", "mutate") != "mutate" or "target" not in r:
            return None, None, ""
        targets = tuple(r["target"]) if isinstance(r["target"], list) else (r["target"],)
        kind = r.get("check")
        if kind == "narrower" and parent is not None and min_combinations is not None                 and not can_narrow(parent["template"], min_combinations):
            kind = None
        check = (lambda parent, h, t: _check(kind, parent, h, t)) if kind else None
        text = (f"\n\n재계획 규칙 (실패 유형에 따라 고정, 코드가 검사한다): target은 {' 또는 '.join(targets)}만 쓴다. "
                + {"hypothesis_changed": "가설의 방향이나 메커니즘을 바꿔라.",
                   "smoother": f"평활 연산({', '.join(SMOOTH_OPS)})을 더하거나 가장 짧은 윈도우를 늘려 회전율을 낮춰라.",
                   "simpler": "노드 수를 부모보다 줄여 구조를 단순하게 하라.",
                   "narrower": "슬롯 조합 수를 부모보다 줄여라 (성과가 좋은 채우기 쪽 값을 남긴다)."}.get(
                       kind, "슬롯 허용 목록을 바꿔라 (성과가 좋은 채우기 쪽으로)." if targets == ("slots",) else ""))
        return targets, check, text
