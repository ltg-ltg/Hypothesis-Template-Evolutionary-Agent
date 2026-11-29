"""국소 변이 (프로토콜 v2, P2). LLM 없이 코드가 템플릿을 한 군데만 바꾼다.

원인 분석 C: LLM 변이는 97%가 구조를 바꿔 부모를 버린다 (유전율 0.33). 구조를 유지한 변이만 개선 쪽이었다.
여기서는 부모 템플릿에서 한 곳만 바꾼 변형을 모두 만들고, 검사를 통과한 것 중 하나를 고른다.

이동 (한 번에 하나)
- 연산자 교체: 같은 종류·같은 단위 규칙의 연산자끼리 (아래 SWAP)
- 윈도우 슬롯 이동: scales는 이웃 시간 척도로, values는 ×0.5 또는 ×2 (반올림, 1 이상)
필드 슬롯과 수식 모양은 바꾸지 않는다. 방향(부호)은 v2의 자동 정렬이 맡는다.
"""
from __future__ import annotations

import numpy as np

from ..eval.template_eval import check_fill_space
from ..expr.grammar import Grammar, Template
from ..expr.nodes import ExprError, Node

SWAP = [("ts_mean", "ts_decay", "ts_min", "ts_max"), ("ts_zscore", "ts_rank"), ("rank", "zscore"), ("log", "slog")]
SCALES = ("short", "mid", "long")


def _replace_at(node: Node, path: tuple[int, ...], op: str) -> Node:
    if not path:
        return Node(op, node.children, name=node.name, value=node.value, window=node.window, wslot=node.wslot)
    kids = list(node.children)
    kids[path[0]] = _replace_at(kids[path[0]], path[1:], op)
    return Node(node.op, tuple(kids), name=node.name, value=node.value, window=node.window, wslot=node.wslot)


def _paths(node: Node, path=()):
    yield path, node
    for i, c in enumerate(node.children):
        yield from _paths(c, path + (i,))


class LocalMutator:
    def __init__(self, g: Grammar, min_combinations: int):
        self.g, self.min_combinations = g, min_combinations
        self.group = {op: grp for grp in SWAP for op in grp}
        self.stats = {"requested": 0, "made": 0, "no_variant": 0}

    def variants(self, t: Template) -> list[tuple[str, Template]]:
        specs = {k: dict(s.spec) for k, s in t.slots.items()}
        out = []
        for path, n in _paths(t.expr):                                   # 연산자 교체
            for alt in self.group.get(n.op, ()):
                if alt != n.op:
                    out.append((f"op:{n.op}->{alt}", _replace_at(t.expr, path, alt), specs))
        for name, s in t.slots.items():                                  # 윈도우 슬롯 이동
            if s.kind != "window":
                continue
            sp = s.spec
            moves = []
            if "scales" in sp:
                idx = sorted(SCALES.index(x) for x in sp["scales"] if x in SCALES)
                if idx and idx[0] > 0:
                    moves.append(("down", {"scales": [SCALES[i - 1] for i in idx]}))
                if idx and idx[-1] < len(SCALES) - 1:
                    moves.append(("up", {"scales": [SCALES[i + 1] for i in idx]}))
            elif "values" in sp:
                for tag, f in (("half", 0.5), ("double", 2.0)):
                    vals = sorted({max(1, int(round(v * f))) for v in sp["values"]})
                    if vals != sorted(sp["values"]):
                        moves.append((tag, {"values": vals}))
            for tag, new in moves:
                out.append((f"window:{name}:{tag}", t.expr, {**specs, name: new}))
        res = []
        for desc, expr, sp in out:
            try:
                v = self.g.template(expr, sp)
                check_fill_space(v, self.min_combinations)
            except ExprError:
                continue
            res.append((desc, v))
        return res

    def mutate(self, t: Template, rng: np.random.Generator, accept) -> tuple[str, Template] | None:
        """accept(template) → True면 받는다 (가설 규칙·금지 패턴·중복 검사는 호출 쪽이 준다)."""
        self.stats["requested"] += 1
        cands = self.variants(t)
        order = rng.permutation(len(cands)) if cands else []
        for i in order:
            desc, v = cands[i]
            if accept(v):
                self.stats["made"] += 1
                return desc, v
        self.stats["no_variant"] += 1
        return None


def map_fills(parent_fills: list[dict], child: Template) -> list[dict]:
    """부모의 채우기를 자식 템플릿으로 옮긴다 (P2 보강, 공통 채우기). 자식 슬롯에서 허용되는 값은 그대로,
    허용되지 않는 윈도우 값은 부모·자식 허용 목록의 중앙값 비율만큼 옮긴 뒤 로그 거리로 가장 가까운 허용 값으로 바꾼다.
    부모 슬롯이 없는 자식 슬롯은 기준값(허용 목록 중앙 원소)."""
    out = []
    for a in parent_fills:
        b = {}
        for name, s in child.slots.items():
            v = a.get(name)
            if v in s.allowed:
                b[name] = s.allowed[list(s.allowed).index(v)]
            elif s.kind == "window" and isinstance(v, (int, float)) and v > 0:
                b[name] = min(s.allowed, key=lambda w: abs(np.log(w) - np.log(v)))
            else:
                b[name] = s.allowed[(len(s.allowed) - 1) // 2]
        out.append(b)
    return out


def map_fills_scaled(parent: Template, parent_fills: list[dict], child: Template) -> list[dict]:
    """윈도우 슬롯이 옮겨진 경우 (window:*): 부모 값에 중앙값 비율을 곱한 뒤 가장 가까운 자식 허용 값."""
    scaled = []
    for a in parent_fills:
        b = dict(a)
        for name, s in child.slots.items():
            ps = parent.slots.get(name)
            if s.kind == "window" and ps is not None and tuple(ps.allowed) != tuple(s.allowed) and name in a:
                ratio = float(np.median(s.allowed)) / float(np.median(ps.allowed))
                b[name] = a[name] * ratio
        scaled.append(b)
    return map_fills(scaled, child)


class Smoother:
    """비용 고려 평활화 변이 (프로토콜 v2, P3). LLM 없이 템플릿 전체를 ts_decay(·, w)로 감싼다.

    근거: v2 첫 단계 풀(344개체)에서 회전율과 비용 손실(IR 비용 전 − 비용 후)의 상관 0.91, 비용 전 IR > 0.3인데
    비용 후 IR < 0.3인 개체 142개. 회전율 0.1 이하에서도 비용 손실이 IR 0.42였다.
    - 대상: 비용 전 학습 IR ≥ min_ir_gross이고 비용 손실 ≥ min_cost_gap인 개체
    - 감싸기: ts_decay(템플릿, w), w ∈ windows. 이미 바깥이 상수 윈도우 ts_decay면 그 윈도우를 다음 값으로 늘린다.
      깊이 한도로 감쌀 수 없으면 바깥 rank·zscore를 ts_decay로 바꾼다 (순위는 포트폴리오 구성에서 다시 매긴다).
    - 재무 필드만 든 수식은 문법의 윈도우 하한(60)에 걸려 windows로는 만들 수 없다. 그때만 fallback_windows를 쓴다.
    슬롯은 그대로다.
    """

    def __init__(self, g: Grammar, min_combinations: int, cfg: dict):
        self.g, self.min_combinations = g, min_combinations
        self.windows = tuple(int(w) for w in cfg["windows"])
        self.fallback = tuple(int(w) for w in cfg.get("fallback_windows", ()))
        self.min_ir_gross, self.min_cost_gap = float(cfg["min_ir_gross"]), float(cfg["min_cost_gap"])
        self.stats = {"requested": 0, "made": 0, "no_variant": 0}

    def eligible(self, ind: dict) -> bool:
        g, n = ind.get("ir_gross_train"), ind.get("ir_net_train")
        if g is None or n is None or not (np.isfinite(g) and np.isfinite(n)):
            return False
        return g >= self.min_ir_gross and g - n >= self.min_cost_gap

    def variants(self, t: Template) -> list[tuple[str, Template]]:
        return self._variants(t, self.windows) or (self._variants(t, self.fallback) if self.fallback else [])

    def _variants(self, t: Template, windows) -> list[tuple[str, Template]]:
        specs = {k: dict(s.spec) for k, s in t.slots.items()}
        e = t.expr
        cands = []
        if e.op == "ts_decay" and e.window is not None:
            inner = e.children[0]
            cands += [(f"smooth:widen{e.window}->{w}", Node("ts_decay", (inner,), window=w)) for w in windows
                      if w > e.window]
        else:
            cands += [(f"smooth:wrap{w}", Node("ts_decay", (e,), window=w)) for w in windows]
            if e.op in ("rank", "zscore"):
                cands += [(f"smooth:replace_{e.op}{w}", Node("ts_decay", e.children, window=w)) for w in windows]
        res, seen = [], set()
        for desc, expr in cands:
            try:
                v = self.g.template(expr, specs)
                check_fill_space(v, self.min_combinations)
            except ExprError:
                continue
            if v.text not in seen:
                seen.add(v.text)
                res.append((desc, v))
        return res

    def mutate(self, t: Template, rng: np.random.Generator, accept) -> tuple[str, Template] | None:
        """감싸기를 우선한다 (바꾸기는 감싸기가 모두 실패할 때만). 같은 종류 안에서는 무작위."""
        self.stats["requested"] += 1
        cands = self.variants(t)
        groups = [[c for c in cands if not c[0].startswith("smooth:replace")],
                  [c for c in cands if c[0].startswith("smooth:replace")]]
        for grp in groups:
            for i in (rng.permutation(len(grp)) if grp else []):
                desc, v = grp[i]
                if accept(v):
                    self.stats["made"] += 1
                    return desc, v
        self.stats["no_variant"] += 1
        return None
