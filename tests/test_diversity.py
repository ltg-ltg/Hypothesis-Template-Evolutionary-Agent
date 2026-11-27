import numpy as np

from hte.expr.grammar import Grammar
from hte.expr.nodes import ExprError
from hte.gen.diversity import DiversityManager, structure_similarity, subtree_keys
from hte.gen.hypothesis import Hypothesis

G = Grammar()


def _h(cat):
    return Hypothesis(0, "s", "m", cat, "", ["price"], "+", "mid", 1)


def _ind(i, text, score, ranks, lineage=None, cat="value"):
    return {"id": i, "template": G.template(text, {}) if "$" not in text else None, "score": score,
            "reb_ranks": ranks, "lineage": i if lineage is None else lineage, "hypothesis": _h(cat)}


def _tmpl(text):
    import re
    slots = {}
    for s in set(re.findall(r"\$(F\d)", text)):
        slots[s] = {"info_types": ["price"]}
    for s in set(re.findall(r"\$(W\d)", text)):
        slots[s] = {"scales": ["mid"]}
    return G.template(text, slots)


def _mk(i, text, score, ranks, lineage=None, cat="value"):
    return {"id": i, "template": _tmpl(text), "score": score, "reb_ranks": ranks,
            "lineage": i if lineage is None else lineage, "hypothesis": _h(cat)}


R = np.random.default_rng(0)
A = R.random((40, 30))
B = R.random((40, 30))


def test_structure_similarity_and_subtrees():
    a = _tmpl("rank(ts_mean(div($F1, $F2), $W1))").expr
    b = _tmpl("zscore(ts_mean(div($F1, $F2), $W1))").expr
    c = _tmpl("ts_std($F1, $W1)").expr
    assert structure_similarity(G, a, a) == 1.0
    assert np.isclose(structure_similarity(G, a, b), 4 / 5)           # ts_mean(div(F,F),W) 공통 (노드 4개)
    assert structure_similarity(G, a, c) == 0.0
    assert set(subtree_keys(G, a, 2)) == {"rank(ts_mean(div(F,F),W))", "ts_mean(div(F,F),W)"}


def test_dedupe_keeps_higher_score():
    dm = DiversityManager(G, np.random.default_rng(0))
    p0 = _mk(0, "ts_mean($F1, $W1)", 0.2, A)
    assert dm.add(p0)["active"]
    worse = _mk(1, "ts_max($F1, $W1)", 0.1, A + 1e-9)                # 상관 1, 점수 낮음 → 들어가지 못한다
    assert not dm.add(worse)["active"] and p0["active"]
    better = _mk(2, "ts_min($F1, $W1)", 0.5, A)                       # 점수 높음 → p0를 뺀다
    res = dm.add(better)
    assert res["active"] and res["removed"] == [0] and not p0["active"]
    other = _mk(3, "ts_std($F1, $W1)", -1.0, B)                       # 상관 낮음 → 그대로 들어간다
    assert dm.add(other)["active"] and len(dm.active) == 2 and dm.n_removed == 2


def test_forbidden_subtrees():
    dm = DiversityManager(G, np.random.default_rng(0))
    dm.cfg["forbidden_subtrees"]["min_active"] = 0
    for i in range(3):
        dm.add(_mk(i, "rank(ts_mean(div($F1, $F2), $W1))" if i < 2 else "ts_std($F1, $W1)", 0.1 * i,
                   R.random((40, 30))))
    forb = dm.forbidden()
    assert "ts_mean(div(F,F),W)" in forb and "div(F,F)" not in forb   # 깊이 1 기본 재료는 막지 않는다
    try:
        dm.check_forbidden(_tmpl("zscore(ts_mean(div($F1, $F2), $W1))").expr, forb)
        raise AssertionError
    except ExprError as e:
        assert "금지" in str(e)
    dm.check_forbidden(_tmpl("rank(div($F1, $F2))").expr, forb)


def test_lineage_pick_and_category_injection():
    dm = DiversityManager(G, np.random.default_rng(1))
    assert dm.cfg["category"]["min_active"] == 10
    dm.cfg["category"]["min_active"] = 0
    for i in range(6):                                                 # 계통 0이 5개, 계통 9가 1개
        dm.add(_mk(i, f"ts_mean($F1, $W1)", 0.1, R.random((40, 30)), lineage=0 if i < 5 else 9,
                   cat="value" if i < 5 else "momentum"))
    picks = [dm.pick_lineage() for _ in range(400)]
    assert 0.25 < picks.count(9) / 400 < 0.75                          # 크기 보정으로 작은 계통도 자주 뽑힌다
    assert dm.pick_lineage(exclude=0) == 9
    assert dm.category_to_inject(["value", "momentum", "reversal", "other"]) == "reversal"
    m = dm.metrics()
    assert m["lineages"] == 2 and m["lineage_entropy"] > 0


def test_rules_wait_for_min_active():
    dm = DiversityManager(G, np.random.default_rng(0))
    for i in range(4):
        dm.add(_mk(i, "rank(ts_mean(div($F1, $F2), $W1))", 0.1, R.random((40, 30)), cat="value"))
    assert dm.forbidden() == [] and dm.category_to_inject(["value", "momentum"]) is None


def test_task_bandit_learns_and_contexts():
    from hte.gen.adaptive import TaskBandit, lineage_context, reward
    cfg = {"improve_window": 2, "priors": {"improving": {"mutate": [1, 1], "crossover": [1, 1], "inject": [1, 1]},
                                           "stagnant": {"mutate": [1, 1], "crossover": [1, 1], "inject": [1, 1]}}}
    b = TaskBandit(np.random.default_rng(0), cfg)
    for _ in range(40):
        b.update("stagnant", "crossover", True)
        b.update("stagnant", "mutate", False)
    picks = [b.choose("stagnant") for _ in range(200)]
    assert picks.count("crossover") > 150 and "mutate" not in picks[:50]
    assert b.choose("stagnant", ("mutate", "inject")) in ("mutate", "inject")
    assert lineage_context({1: [0.1]}, 1, 2) == "improving"                  # 새 계통
    assert lineage_context({1: [0.1, 0.1, 0.1, 0.1]}, 1, 2) == "stagnant"
    assert lineage_context({1: [0.1, 0.1, 0.1, 0.3]}, 1, 2) == "improving"
    assert reward(0.5, 0.2) and not reward(0.1, 0.2) and not reward(float("nan"), 0.2) and reward(0.1, float("nan"))
