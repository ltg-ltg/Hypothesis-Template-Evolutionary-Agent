"""완성 수식 → 신호 배열.

    ev = Evaluator.from_panels(grammar, panels)          # 전체 기간
    sig = ev.evaluate(node)                              # float32 (T × N), 유니버스 밖은 NaN

- 횡단면 연산자의 입력은 유니버스 밖을 NaN으로 지운다 (매매 대상 안에서만 순위를 매긴다).
- 하위 수식 결과는 정규형 문자열을 키로 LRU 캐시에 둔다 (K번 채우기·변이에서 공통 부분 재사용).
- 계산은 float64, 캐시와 반환은 float32.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Mapping

import numpy as np

from .grammar import Grammar
from .nodes import Node
from .ops import Ops


class Evaluator:
    def __init__(self, grammar: Grammar, fields: Mapping[str, np.ndarray], universe: np.ndarray,
                 cache_size: int = 32):
        self.g = grammar
        self.fields = fields                  # {이름: (T × N) 배열}. 메모리 매핑도 된다
        self.universe = np.asarray(universe, dtype=bool)
        self.ops = Ops(grammar.numeric["min_periods_ratio"], grammar.numeric["min_cs_count"])
        self.cache_size = cache_size
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self.n_computed = 0                   # 캐시 밖에서 계산한 노드 수 (비용 측정용)

    @classmethod
    def from_panels(cls, grammar: Grammar, panels, rows: slice | None = None, cache_size: int = 32) -> "Evaluator":
        rows = rows or slice(None)

        class _Fields(Mapping):
            def __getitem__(self, name):
                return panels[name][rows]

            def __iter__(self):
                return iter(grammar.fields)

            def __len__(self):
                return len(grammar.fields)

        return cls(grammar, _Fields(), np.asarray(panels.universe[rows]), cache_size)

    def clear_cache(self) -> None:
        self._cache.clear()

    def evaluate(self, node: Node) -> np.ndarray:
        self.g.check(node)
        out = self._eval(self.g.canonical(node))
        return np.where(self.universe, out, np.nan).astype(np.float32)

    def _eval(self, node: Node) -> np.ndarray:
        if node.op == "field":
            return np.asarray(self.fields[node.name], dtype=np.float64)
        key = node.text
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
            return hit.astype(np.float64)
        out = self._compute(node)
        self.n_computed += 1
        if self.cache_size > 0:
            self._cache[key] = out.astype(np.float32)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return out

    def _arg(self, node: Node):
        return float(node.value) if node.op == "const" else self._eval(node)

    def _compute(self, node: Node) -> np.ndarray:
        kind = self.g.kind(node.op)
        fn = getattr(self.ops, node.op)
        if kind == "unary":
            return fn(self._eval(node.children[0]))
        if kind == "binary":
            a, b = (self._arg(c) for c in node.children)
            out = fn(a, b)
            return np.broadcast_to(out, self.universe.shape).copy() if np.ndim(out) == 0 else out
        if kind == "ts":
            return fn(self._eval(node.children[0]), node.window)
        if kind == "ts2":
            return fn(self._eval(node.children[0]), self._eval(node.children[1]), node.window)
        if kind == "cs":
            x = self._eval(node.children[0])
            return fn(np.where(self.universe, x, np.nan))
        raise ValueError(f"모르는 kind: {kind}")
