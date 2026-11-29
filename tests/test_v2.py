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
