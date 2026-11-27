"""문법에서 무작위 템플릿을 뽑는다. 대조군 기준선과 GP·LLM 방식의 초기화에 쓴다.

- 필드 리프는 필드 슬롯이 된다. 슬롯마다 정보 유형 하나를 무작위로 고른다 (이미 만든 슬롯을 다시 쓸 수도 있다).
- 윈도우는 윈도우 슬롯이 된다. 슬롯마다 시간 척도 하나를 고른다.
- 문법·단위·윈도우 검사(Grammar.template)를 통과할 때까지 다시 뽑는다.
- 같은 연산자의 두 인자가 똑같은 하위 수식이면 버린다 (div(x, x) 같은 상수 신호).
"""
from __future__ import annotations

import numpy as np

from ..expr.grammar import Grammar, Template
from ..expr.nodes import ExprError, Node


class RandomTemplateGenerator:
    def __init__(self, grammar: Grammar, rng: np.random.Generator, min_combinations: int = 1):
        self.g, self.rng = grammar, rng
        self.min_combinations = min_combinations
        self.s = grammar.sampling
        self.by_kind: dict[str, tuple[list[str], np.ndarray]] = {}
        for kind in ("unary", "binary", "ts", "ts2", "cs"):
            names = [n for n, sp in grammar.operators.items() if sp["kind"] == kind and sp.get("weight", 1) > 0]
            w = np.array([grammar.operators[n].get("weight", 1) for n in names], dtype=float)
            self.by_kind[kind] = (names, w / w.sum())
        kw = self.s["kind_weights"]
        self.kinds = [k for k in kw if self.by_kind[k][0]]
        p = np.array([kw[k] for k in self.kinds], dtype=float)
        self.kind_p = p / p.sum()
        self.info_types = sorted(grammar.info_types)
        self.scales = sorted(grammar.scales)
        self.n_rejected = 0

    def _choice(self, items, p=None):
        return items[self.rng.choice(len(items), p=p)]

    def generate(self, max_tries: int = 500) -> Template:
        for _ in range(max_tries):
            self._fslots: dict[str, dict] = {}
            self._wslots: dict[str, dict] = {}
            depth = int(self._choice(self.s["depths"]))
            node = self._node(depth, force=True)
            if node is None or _has_twin_args(node):
                self.n_rejected += 1
                continue
            try:
                t = self.g.template(node, {**self._fslots, **self._wslots})
            except ExprError:
                self.n_rejected += 1
                continue
            if t.n_combinations() < self.min_combinations:
                self.n_rejected += 1
                continue
            return t
        raise RuntimeError("무작위 템플릿 생성 실패 (설정을 확인)")

    def _leaf(self) -> Node:
        if self._fslots and self.rng.random() < self.s["reuse_field_slot_prob"]:
            return Node("fslot", name=self._choice(list(self._fslots)))
        name = f"F{len(self._fslots) + 1}"
        self._fslots[name] = {"info_types": [self._choice(self.info_types)]}
        return Node("fslot", name=name)

    def _window(self) -> str:
        if self._wslots and self.rng.random() < self.s["reuse_window_slot_prob"]:
            return self._choice(list(self._wslots))
        name = f"W{len(self._wslots) + 1}"
        self._wslots[name] = {"scales": [self._choice(self.scales)]}
        return name

    def _node(self, depth: int, force: bool = False) -> Node | None:
        if depth == 0 or (not force and self.rng.random() < self.s["terminal_prob"]):
            return self._leaf()
        kind = self._choice(self.kinds, self.kind_p)
        names, p = self.by_kind[kind]
        op = self._choice(names, p)
        if kind in ("unary", "cs"):
            return Node(op, (self._node(depth - 1, force),))
        if kind == "ts":
            return Node(op, (self._node(depth - 1, force),), wslot=self._window())
        a = self._node(depth - 1, force)
        b = self._node(depth - 1, False)
        if self.rng.random() < 0.5:
            a, b = b, a
        if kind == "binary":
            return Node(op, (a, b))
        return Node(op, (a, b), wslot=self._window())


def _has_twin_args(node: Node) -> bool:
    for n in node.walk():
        if len(n.children) == 2 and n.children[0].text == n.children[1].text:
            return True
    return False
