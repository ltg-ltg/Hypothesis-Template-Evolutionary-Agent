"""방식 A: 유전 프로그래밍(GP) 기준선. 개체는 완성 수식 (슬롯 없음).

- 초기화: 무작위 템플릿을 무작위로 채운 수식
- 선택: 토너먼트. 엘리트 보존
- 교차: 부분 트리 교환 / 변이: 부분 트리 교체, 점 변이(필드는 같은 단위 필드로, 윈도우는 허용 윈도우로,
  연산자는 같은 kind로)
- 적합도: 잠정 점수 (eval.yaml score). 평가 1회 = 예산 1회. 같은 수식(alpha_id)은 다시 평가하지 않는다
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..expr.grammar import Grammar
from ..expr.nodes import ExprError, Node
from .random_template import RandomTemplateGenerator

Path = tuple[int, ...]


def paths(node: Node, prefix: Path = ()) -> list[tuple[Path, Node]]:
    out = [(prefix, node)]
    for i, c in enumerate(node.children):
        out += paths(c, prefix + (i,))
    return out


def replace(node: Node, path: Path, new: Node) -> Node:
    if not path:
        return new
    kids = list(node.children)
    kids[path[0]] = replace(kids[path[0]], path[1:], new)
    return Node(node.op, tuple(kids), name=node.name, value=node.value, window=node.window, wslot=node.wslot)


@dataclass
class GPConfig:
    pop_size: int = 20
    tournament: int = 3
    elite: int = 2
    p_crossover: float = 0.5
    p_subtree: float = 0.25        # 나머지는 점 변이
    max_tries: int = 50


class GP:
    def __init__(self, grammar: Grammar, rng: np.random.Generator, cfg: GPConfig | None = None):
        self.g, self.rng, self.cfg = grammar, rng, cfg or GPConfig()
        self.rt = RandomTemplateGenerator(grammar, rng)
        self.windows = sorted({w for ws in grammar.scales.values() for w in ws})
        self.by_unit: dict = {}
        for f in grammar.fields:
            self.by_unit.setdefault(grammar.field_unit(f), []).append(f)
        self.by_kind: dict[str, list[str]] = {}
        for op, k in grammar.ops.items():
            self.by_kind.setdefault(k, []).append(op)

    # ------------------------------------------------------------ 생성
    def random_expr(self, depth: int | None = None) -> Node:
        for _ in range(self.cfg.max_tries):
            if depth is None:
                t = self.rt.generate()
            else:
                self.rt._fslots, self.rt._wslots = {}, {}
                node = self.rt._node(depth, force=True)
                try:
                    t = self.g.template(node, {**self.rt._fslots, **self.rt._wslots})
                except ExprError:
                    continue
            a = self.g.sample_fills(t, 1, self.rng, include_reference=False)
            if a:
                try:
                    return self.g.fill(t, a[0])
                except ExprError:
                    continue
        raise RuntimeError("무작위 수식 생성 실패")

    def _valid(self, node: Node) -> bool:
        try:
            self.g.check(node)
            return True
        except ExprError:
            return False

    # ------------------------------------------------------------ 연산
    def select(self, pop: list[tuple[Node, float]]) -> Node:
        idx = self.rng.choice(len(pop), size=min(self.cfg.tournament, len(pop)), replace=False)
        return max((pop[i] for i in idx), key=lambda p: p[1])[0]

    def crossover(self, a: Node, b: Node) -> Node | None:
        pa, pb = paths(a), [p for p in paths(b) if p[0]]       # b의 루트는 빼고
        if not pb:
            return None
        for _ in range(self.cfg.max_tries):
            path, _ = pa[self.rng.integers(len(pa))]
            _, sub = pb[self.rng.integers(len(pb))]
            child = replace(a, path, sub)
            if child.text != a.text and self._valid(child):
                return child
        return None

    def subtree_mutation(self, a: Node) -> Node | None:
        pa = paths(a)
        for _ in range(self.cfg.max_tries):
            path, _ = pa[self.rng.integers(len(pa))]
            child = replace(a, path, self.random_expr(depth=int(self.rng.integers(1, 3))))
            if self._valid(child):
                return child
        return None

    def point_mutation(self, a: Node) -> Node | None:
        pa = paths(a)
        for _ in range(self.cfg.max_tries):
            path, n = pa[self.rng.integers(len(pa))]
            if n.op == "field":
                opts = [f for f in self.by_unit[self.g.field_unit(n.name)] if f != n.name]
                new = Node("field", name=opts[self.rng.integers(len(opts))]) if opts else None
            elif n.op == "const":
                new = Node("const", value=round(float(n.value) * float(self.rng.choice([0.5, 2.0, -1.0])), 4))
            else:
                k = self.g.kind(n.op)
                if n.window is not None and self.rng.random() < 0.5:
                    w = int(self.rng.choice([x for x in self.windows if x != n.window]))
                    new = Node(n.op, n.children, window=w)
                else:
                    ops = [o for o in self.by_kind[k] if o != n.op]
                    if not ops:
                        continue
                    new = Node(ops[self.rng.integers(len(ops))], n.children, window=n.window)
            if new is None:
                continue
            child = replace(a, path, new)
            if self._valid(child):
                return child
        return None

    def offspring(self, pop: list[tuple[Node, float]]) -> Node | None:
        r = self.rng.random()
        a = self.select(pop)
        if r < self.cfg.p_crossover:
            return self.crossover(a, self.select(pop))
        if r < self.cfg.p_crossover + self.cfg.p_subtree:
            return self.subtree_mutation(a)
        return self.point_mutation(a)
