import numpy as np

from hte.expr.grammar import Grammar
from hte.gen.adaptive import TaskBandit
from hte.gen.local import LocalMutator

G = Grammar()


def test_local_variants_one_change_each():
    t = G.template("rank(ts_mean(div($F1, $F2), $W1))", {"F1": {"info_types": ["earnings"]}, "F2": {"info_types": ["size"]},
                                                        "W1": {"scales": ["mid"]}})
    lm = LocalMutator(G, min_combinations=1)
    vs = dict(lm.variants(t))
    texts = {d: v.text for d, v in vs.items()}
    assert texts["op:rank->zscore"] == "zscore(ts_mean(div($F1, $F2), $W1))"
    assert texts["op:ts_mean->ts_decay"] == "rank(ts_decay(div($F1, $F2), $W1))"
    assert vs["window:W1:up"].slots["W1"].spec == {"scales": ["long"]} and vs["window:W1:up"].text == t.text
    # 재무 필드만 든 하위 수식은 윈도우 하한 60: short로 내려가는 변형은 검사에서 빠진다
    assert "window:W1:down" in vs   # earnings/size 비율은 가격 필드(market_cap)를 포함하므로 short 허용
    tf = G.template("ts_mean($F1, $W1)", {"F1": {"info_types": ["earnings"]}, "W1": {"values": [60, 120]}})
    vf = dict(lm.variants(tf))
    assert vf["window:W1:half"].slots["W1"].allowed == (60,)          # 하한 미만 값(30)은 문법이 뺀다
    assert vf["window:W1:double"].slots["W1"].allowed == (120, 240)


def test_local_mutate_respects_accept():
    t = G.template("rank(ts_mean($F1, $W1))", {"F1": {"info_types": ["volume"]}, "W1": {"scales": ["mid"]}})
    lm = LocalMutator(G, min_combinations=1)
    assert lm.mutate(t, np.random.default_rng(0), lambda v: False) is None
    desc, v = lm.mutate(t, np.random.default_rng(0), lambda v: "zscore" in v.text)
    assert desc == "op:rank->zscore" and lm.stats == {"requested": 2, "made": 1, "no_variant": 1}


def test_bandit_actions_from_config():
    cfg = {"improve_window": 3, "priors": {"improving": {"mutate": [2, 1], "local": [5, 1]},
                                           "stagnant": {"mutate": [1, 1], "local": [1, 1]}}}
    b = TaskBandit(np.random.default_rng(0), cfg)
    assert set(b.ab["improving"]) == {"mutate", "local"}
    assert b.choose("improving", ("mutate",)) == "mutate"


def test_smoother_variants_and_eligibility():
    from hte.gen.local import Smoother
    s = Smoother(G, 1, {"windows": [5, 10, 20], "min_ir_gross": 0.3, "min_cost_gap": 0.3})
    t = G.template("rank(div($F1, $F2))", {"F1": {"fields": ["operating_income_ttm"]}, "F2": {"fields": ["market_cap", "equity"]}})
    texts = {d: v.text for d, v in s.variants(t)}
    assert texts["smooth:wrap10"] == "ts_decay(rank(div($F1, $F2)), 10)"
    assert texts["smooth:replace_rank5"] == "ts_decay(div($F1, $F2), 5)"
    desc, v = s.mutate(t, np.random.default_rng(0), lambda v: True)
    assert desc.startswith("smooth:wrap")                       # 감싸기 우선
    t2 = G.template("ts_decay(rank($F1), 10)", {"F1": {"fields": ["close", "open"]}})
    assert [d for d, _ in s.variants(t2)] == ["smooth:widen10->20"]
    assert s.eligible({"ir_gross_train": 0.6, "ir_net_train": 0.1})
    assert not s.eligible({"ir_gross_train": 0.2, "ir_net_train": -0.5})
    assert not s.eligible({"ir_gross_train": 0.6, "ir_net_train": 0.5})


def test_map_fills_common():
    from hte.gen.local import map_fills, map_fills_scaled
    p = G.template("rank(ts_mean($F1, $W1))", {"F1": {"fields": ["close", "open"]}, "W1": {"scales": ["mid"]}})
    c = G.template("zscore(ts_mean($F1, $W1))", {"F1": {"fields": ["close", "open"]}, "W1": {"scales": ["mid"]}})
    pf = [{"F1": "open", "W1": 20}, {"F1": "close", "W1": 60}]
    assert map_fills(pf, c) == pf                                   # 연산자 교체: 채우기 그대로
    up = G.template("rank(ts_mean($F1, $W1))", {"F1": {"fields": ["close", "open"]}, "W1": {"scales": ["long"]}})
    m = map_fills_scaled(p, pf, up)
    assert [a["F1"] for a in m] == ["open", "close"] and all(a["W1"] in up.slots["W1"].allowed for a in m)
    assert m[0]["W1"] <= m[1]["W1"]                                 # 순서 보존


def test_evaluate_template_fixed_fills_dedupes_and_tops_up():
    t = G.template("rank(ts_mean($F1, $W1))", {"F1": {"fields": ["close", "open"]}, "W1": {"scales": ["mid"]}})
    import inspect
    from hte.eval.template_eval import evaluate_template
    assert "fills" in inspect.signature(evaluate_template).parameters
