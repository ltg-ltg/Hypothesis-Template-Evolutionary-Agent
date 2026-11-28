"""H2 제안 단계 다양성: 새 가설을 제안할 때 목표(덜 나온 카테고리 + 아직 함께 쓴 적 없는 정보 유형 쌍)를 준다.

사후 필터(E의 중복 제거·카테고리 비중)와 달리 제안 자체를 빈 곳으로 보낸다. 규칙은 config/longrun.yaml의 proposal_diversity.
- 카테고리: 활성 풀에서 가장 적은 카테고리 (other 제외, 동률은 난수). 호출한 쪽이 카테고리를 정하면 그것을 쓴다.
- 정보 유형 쌍: 지금까지 제안된 모든 가설에서 함께 쓴 적 없는 쌍 중, 한쪽이 카테고리의 힌트 정보 유형인 것 (난수).
- 검사(코드): 가설의 카테고리·정보 유형에 둘 다 들어 있고, 템플릿이 두 정보 유형의 필드를 실제로 쓴다.
"""
from __future__ import annotations

import itertools
from collections import Counter

import numpy as np

from ..expr.grammar import Grammar, Template
from ..expr.nodes import ExprError
from .hypothesis import Hypothesis


def template_info_types(g: Grammar, t: Template) -> set[str]:
    out = {g.fields[f]["info_type"] for s in t.slots.values() if s.kind == "field" for f in s.allowed}
    out |= {g.fields[n.name]["info_type"] for n in t.expr.walk() if n.op == "field"}
    return out


class ProposalTargeter:
    def __init__(self, g: Grammar, categories: dict, rng: np.random.Generator):
        self.g, self.categories, self.rng = g, categories, rng
        self.types = list(g.info_types)
        self.used: set[frozenset] = set()
        self.log: list[dict] = []

    def observe(self, h: Hypothesis) -> None:
        for a, b in itertools.combinations(sorted(set(h.info_types)), 2):
            self.used.add(frozenset((a, b)))

    def target(self, active: list[dict], category: str | None = None) -> tuple[str, tuple[str, str] | None]:
        if category is None:
            cnt = Counter(p["hypothesis"].category for p in active)
            cands = [c for c in self.categories if c != "other"]
            low = min(cnt.get(c, 0) for c in cands)
            ties = [c for c in cands if cnt.get(c, 0) == low]
            category = ties[int(self.rng.integers(len(ties)))]
        hints = set(self.categories[category].get("info_types") or [])
        free = [(a, b) for a, b in itertools.combinations(self.types, 2) if frozenset((a, b)) not in self.used]
        pref = [p for p in free if hints & set(p)] if hints else free
        pool = pref or free
        pair = pool[int(self.rng.integers(len(pool)))] if pool else None
        return category, pair

    @staticmethod
    def directive(category: str, pair: tuple[str, str] | None) -> str:
        if pair is None:
            return ""
        return (f"\n\n제안 목표 (코드가 검사한다): 카테고리 {category}. 정보 유형 {pair[0]}와 {pair[1]}를 함께 쓰는 가설 "
                f"(info_types에 둘 다 넣는다). 이 조합은 아직 아무 가설도 쓰지 않았다. 두 정보가 함께 의미가 있는 메커니즘을 세워라.")

    def hyp_ok(self, h: Hypothesis, category: str, pair) -> bool:
        return pair is None or (h.category == category and set(pair) <= set(h.info_types))

    def template_check(self, pair):
        def check(h: Hypothesis, t: Template) -> None:
            if pair is None:
                return
            miss = set(pair) - template_info_types(self.g, t)
            if miss:
                raise ExprError(f"제안 목표: 템플릿이 정보 유형 {pair[0]}와 {pair[1]}의 필드를 모두 써야 한다 "
                                f"(빠진 것: {sorted(miss)})")
        return check
