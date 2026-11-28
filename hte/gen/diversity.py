"""다양성·중복 관리 (E 이후): 활성 풀, 계통 선택, 부분 트리 빈도, 구조 유사도, 다양성 지표.

구조 비교는 슬롯 값을 지운 구조 키(Grammar.structure_key)로 한다.
구조 유사도(a, b) = 두 템플릿에 공통으로 있는 (루트 있는) 부분 트리 중 가장 큰 것의 노드 수 ÷ 큰 쪽 템플릿의 노드 수.
AST 거리 = 1 − 구조 유사도.
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from ..config import load_yaml
from ..eval.metrics import signal_corr
from ..expr.grammar import Grammar
from ..expr.nodes import ExprError, Node


def subtree_keys(g: Grammar, node: Node, min_depth: int = 1) -> dict[str, int]:
    """{부분 트리 구조 키: 노드 수}. 리프는 빼고, min_depth 이상만."""
    out = {}
    for n in node.walk():
        if not n.is_leaf and n.depth >= min_depth:
            out[g.structure_key(n)] = n.n_nodes
    return out


def structure_similarity(g: Grammar, a: Node, b: Node) -> float:
    ka, kb = subtree_keys(g, a), subtree_keys(g, b)
    common = [ka[k] for k in ka.keys() & kb.keys()]
    return max(common, default=0) / max(a.n_nodes, b.n_nodes)


def _fit(p) -> float:
    s = p["score"]
    return s if s == s else -np.inf


class DiversityManager:
    def __init__(self, g: Grammar, rng: np.random.Generator):
        cfg = load_yaml("diversity.yaml")
        self.cfg, self.g, self.rng = cfg, g, rng
        self.version = cfg["version"]
        self.active: list[dict] = []
        self.n_removed = 0
        self.terminated: set[int] = set()     # G3: 종료한 계통 (부모로 고르지 않는다). E·G1·G2에서는 비어 있다
        self.no_parent: set[int] = set()      # H3: 자유 형식 개체의 계통 (활성 풀·중복 판정에는 남고 부모가 되지 않는다)

    # ------------------------------------------------------------ 활성 풀
    def add(self, ind: dict) -> dict:
        """새 개체를 활성 풀에 넣는다. 상관 중복이면 점수가 낮은 쪽을 뺀다. 반환: 기록용 요약."""
        thr = self.cfg["dedupe"]["corr"]
        clash = []
        for p in self.active:
            c = abs(signal_corr(ind["reb_ranks"], p["reb_ranks"]))
            if np.isfinite(c) and c >= thr:
                clash.append(p)
        if clash and all(_fit(ind) <= _fit(p) for p in clash):
            ind["active"] = False
            self.n_removed += 1
            return {"active": False, "removed": [], "clash": [p["id"] for p in clash]}
        removed = [p for p in clash if _fit(p) < _fit(ind)]
        for p in removed:
            p["active"] = False
        self.active = [p for p in self.active if p not in removed]
        self.n_removed += len(removed)
        ind["active"] = True
        self.active.append(ind)
        return {"active": True, "removed": [p["id"] for p in removed], "clash": [p["id"] for p in clash]}

    # ------------------------------------------------------------ 부분 트리
    def forbidden(self) -> list[str]:
        c = self.cfg["forbidden_subtrees"]
        if len(self.active) < c.get("min_active", 0):
            return []
        cnt = Counter()
        for p in self.active:
            cnt.update(set(subtree_keys(self.g, p["template"].expr, c["min_depth"])))
        return [k for k, n in cnt.most_common(c["top_n"]) if n >= c["min_count"]]

    def check_forbidden(self, expr: Node, forbidden: list[str]) -> None:
        hit = set(subtree_keys(self.g, expr, self.cfg["forbidden_subtrees"]["min_depth"])) & set(forbidden)
        if hit:
            raise ExprError(f"자주 나온 패턴이라 금지된 부분 구조를 썼다: {sorted(hit)} "
                            "(F=필드, W=윈도우 자리). 다른 구조를 써라")

    # ------------------------------------------------------------ 부모 선택
    def _adjusted(self, p: dict) -> float:
        sims = [structure_similarity(self.g, p["template"].expr, q["template"].expr)
                for q in self.active if q is not p]
        return _fit(p) - self.cfg["structure_penalty"] * max(sims, default=0.0)

    def pick_lineage(self, exclude: int | None = None) -> int | None:
        groups: dict[int, list[dict]] = {}
        for p in self.active:
            if p["lineage"] != exclude and p["lineage"] not in self.terminated and p["lineage"] not in self.no_parent:
                groups.setdefault(p["lineage"], []).append(p)
        if not groups:
            return None
        lins = sorted(groups, key=lambda L: -max(_fit(p) for p in groups[L]))
        n = len(lins)
        w = np.array([(n - i) / math.sqrt(len(groups[L])) for i, L in enumerate(lins)], dtype=float)
        return int(lins[self.rng.choice(n, p=w / w.sum())])

    def pick_parent(self, k: int, exclude_lineage: int | None = None, lineage: int | None = None) -> dict | None:
        """lineage를 주면 그 계통 안에서 고른다 (G1: 계통을 먼저 정한 뒤 행동을 고른다)."""
        L = lineage if lineage is not None else self.pick_lineage(exclude_lineage)
        if L is None:
            return None
        members = [p for p in self.active if p["lineage"] == L]
        if not members:
            return None
        idx = self.rng.choice(len(members), size=min(k, len(members)), replace=False)
        return max((members[i] for i in idx), key=self._adjusted)

    # ------------------------------------------------------------ 카테고리
    def category_to_inject(self, categories: list[str]) -> str | None:
        if not self.active or len(self.active) < self.cfg["category"].get("min_active", 0):
            return None
        cnt = Counter(p["hypothesis"].category for p in self.active)
        if max(cnt.values()) / len(self.active) <= self.cfg["category"]["max_share"]:
            return None
        cands = [c for c in categories if c != "other"]
        return min(cands, key=lambda c: (cnt.get(c, 0), cands.index(c)))

    # ------------------------------------------------------------ 지표
    def metrics(self) -> dict:
        act = self.active
        lin = Counter(p["lineage"] for p in act)
        n = len(act)
        ent = -sum((v / n) * math.log(v / n) for v in lin.values()) if n else 0.0
        dists = [1 - structure_similarity(self.g, a["template"].expr, b["template"].expr)
                 for i, a in enumerate(act) for b in act[i + 1:]]
        return {"active": n, "lineages": len(lin), "lineage_entropy": round(ent, 3),
                "mean_ast_distance": round(float(np.mean(dists)), 3) if dists else None,
                "categories": dict(Counter(p["hypothesis"].category for p in act)), "removed": self.n_removed}
