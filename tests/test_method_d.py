import json

import numpy as np

from hte.expr.grammar import Grammar
from hte.gen.diagnostics import Diagnoser, ReflectionMemory, diagnosis_text, most_similar
from hte.gen.evolve import LLMEvolverD
from hte.gen.hypothesis import Hypothesis, LLMHypothesisGeneratorC
from tests.test_method_c import FakeLLM, _slot

G = Grammar()
D = Diagnoser(threshold=0.04, min_t=1.65)


def _r(**kw):
    base = {"score": -0.5, "t_median": 0.5, "ic_train": 0.02, "ic_valid": 0.02, "ir_gross_train": 0.5,
            "ir_gross_valid": 0.5, "ir_net_train": 0.2, "ir_net_valid": 0.1, "turnover_valid": 0.1, "score_spread": 0.1}
    return {**base, **kw}


def test_classify_order():
    assert D.classify(_r(score=0.3, t_median=2.0), 0.0) == "pass"
    assert D.classify(_r(ic_train=-0.01), 0.0) == "sign_mismatch"
    assert D.classify(_r(ic_train=0.005, ic_valid=-0.005, ir_gross_train=0.1, ir_gross_valid=-0.1), 0.0) == "no_effect"
    assert D.classify(_r(ir_gross_train=1.2, ir_net_train=-1.0, turnover_valid=0.7), 0.0) == "high_turnover"
    assert D.classify(_r(ir_net_train=1.2, ir_net_valid=0.1), 0.0) == "overfit"
    assert D.classify(_r(score_spread=0.9), 0.0) == "slot_unstable"
    assert D.classify(_r(), 0.9) == "high_corr"
    assert D.classify(_r(), 0.1) == "weak"


def _ind(i, h, text, slots, score=0.1):
    t = G.template(text, slots)
    return {"id": i, "hypothesis": h, "template": t, "slots_text": "", "score": score, "failure": "weak",
            "op": "init", "ir_net_train": 0.2, "ir_net_valid": 0.1, "reb_ranks": np.random.default_rng(i).random((30, 20)),
            "fills": [{"fill": {"F1": "close"}, "score": 0.1}], "yearly": {2016: 0.01}}


H = Hypothesis(0, "변동성이 낮을수록 수익률이 높다", "복권 선호", "volatility", "", ["return"], "-", "mid", 1)
H2 = Hypothesis(1, "이익수익률이 높을수록 높다", "저평가", "value", "", ["earnings", "size"], "+", "mid", 1)
P = _ind(0, H, "ts_std($F1, $W1)", {"F1": {"info_types": ["return"]}, "W1": {"values": [10, 20, 60]}})
P2 = _ind(1, H2, "div($F1, $F2)", {"F1": {"info_types": ["earnings"]}, "F2": {"info_types": ["size"]}})
HJ = {"statement": H.statement, "mechanism": H.mechanism, "category": "volatility", "other_label": "",
      "info_types": ["return"], "direction": "-", "horizon": "mid"}


def test_diagnosis_and_memory_text():
    ind = {**P, "similar": P2, "max_corr": 0.3}
    txt = diagnosis_text(ind)
    assert "ts_std($F1, $W1)" in txt and "가장 비슷한" in txt and "연도별" in txt
    mem = ReflectionMemory(5)
    mem.add(P)
    assert "약함" in mem.text()
    c, who = most_similar(P["reb_ranks"], [P, P2], exclude=0)
    assert who is P2


def test_mutation_one_stage_check_and_repair():
    slots_same = [_slot("F1", "field", info_types=["return"]), _slot("W1", "window", values=[10, 20, 60])]
    slots_new = [_slot("F1", "field", info_types=["return"]), _slot("W1", "window", values=[20, 60, 120])]
    llm = FakeLLM([
        # target=slots인데 수식을 바꿨다 → 오류 → 수정
        {"target": "slots", "rationale": "r", "hypothesis": HJ, "template": {"expr": "ts_mean($F1, $W1)", "slots": slots_same}},
        {"target": "slots", "rationale": "r", "hypothesis": HJ, "template": {"expr": "ts_std($F1, $W1)", "slots": slots_new}},
    ])
    evo = LLMEvolverD(LLMHypothesisGeneratorC(G, llm, min_combinations=3), repair_rounds=1)
    child = evo.mutate(P, "", 5, set(), 0)
    assert child is not None and child.op == "mutate:slots" and child.parents == [0]
    assert child.template.slots["W1"].allowed == (20, 60, 120)
    assert "수식은 ts_std($F1, $W1) 그대로" in llm.calls[1][1][-1]["content"]


def test_crossover_info_type_union():
    bad = {**HJ, "category": "value", "info_types": ["return", "volume"]}
    good = {**HJ, "category": "value", "direction": "+", "info_types": ["return", "earnings", "size"]}
    tmpl = {"expr": "mul(rank(div($F1, $F2)), neg(rank(ts_std($F3, $W1))))",
            "slots": [_slot("F1", "field", info_types=["earnings"]), _slot("F2", "field", info_types=["size"]),
                      _slot("F3", "field", info_types=["return"]), _slot("W1", "window", values=[20, 60])]}
    llm = FakeLLM([{"target": "crossover", "rationale": "r", "hypothesis": bad, "template": tmpl},
                   {"target": "crossover", "rationale": "r", "hypothesis": good, "template": tmpl}])
    evo = LLMEvolverD(LLMHypothesisGeneratorC(G, llm, min_combinations=3), repair_rounds=1)
    child = evo.crossover(P, P2, "", 5, set(), 0)
    assert child is not None and child.op == "crossover" and child.parents == [0, 1]
    assert "합집합" not in json.dumps(evo.stats["errors"]) and "volume" in llm.calls[1][1][-1]["content"]


def test_g2_replan_rules_and_forced_target():
    from hte.gen.replan import Replanner
    rp = Replanner()
    assert rp.action("no_effect", True) == "inject"
    assert rp.action("high_corr", True) == "crossover" and rp.action("high_corr", False) == "inject"
    assert rp.action("weak", True) == "mutate" and rp.mutation_rule("weak") == (None, None, "")
    targets, check, text = rp.mutation_rule("slot_unstable")
    assert targets == ("slots",) and "조합 수" in text
    p4 = _ind(0, H, "ts_std($F1, $W1)", {"F1": {"info_types": ["return"]}, "W1": {"values": [5, 10, 20, 60]}})
    slots_same = [_slot("F1", "field", info_types=["return"]), _slot("W1", "window", values=[5, 10, 20, 60])]
    slots_wide = [_slot("F1", "field", info_types=["return"]), _slot("W1", "window", values=[5, 10, 20, 60, 120])]
    slots_narrow = [_slot("F1", "field", info_types=["return"]), _slot("W1", "window", values=[10, 20, 60])]
    llm = FakeLLM([
        {"target": "structure", "rationale": "r", "hypothesis": HJ, "template": {"expr": "ts_mean($F1, $W1)", "slots": slots_same}},
        {"target": "slots", "rationale": "r", "hypothesis": HJ, "template": {"expr": "ts_std($F1, $W1)", "slots": slots_wide}},
        {"target": "slots", "rationale": "r", "hypothesis": HJ, "template": {"expr": "ts_std($F1, $W1)", "slots": slots_narrow}},
    ])
    evo = LLMEvolverD(LLMHypothesisGeneratorC(G, llm, min_combinations=3), repair_rounds=2)
    child = evo.mutate(p4, "", 5, set(), 0, None, None, targets, check, text)
    assert child is not None and child.op == "mutate:slots"
    assert "재계획 규칙: target은 slots" in llm.calls[1][1][-1]["content"]
    assert "조합 수를 부모" in llm.calls[2][1][-1]["content"]
    assert "재계획 규칙" in llm.calls[0][1][1]["content"]


def test_g2_smoother_and_simpler_checks():
    from hte.expr.nodes import ExprError
    from hte.gen.replan import _check
    import pytest
    t_smooth = G.template("ts_mean(ts_std($F1, $W1), 5)", {"F1": {"info_types": ["return"]}, "W1": {"values": [10, 20, 60]}})
    _check("smoother", P, H, t_smooth)
    with pytest.raises(ExprError):
        _check("smoother", P, H, P["template"])
    with pytest.raises(ExprError):
        _check("simpler", P, H, t_smooth)


def test_g3_slot_unstable_fallback_and_termination_filter():
    from hte.gen.diversity import DiversityManager
    from hte.gen.replan import Replanner, can_narrow
    assert not can_narrow(P["template"], 3)                      # 1 × 3 → 줄이면 2 < 3
    rp = Replanner()
    targets, check, text = rp.mutation_rule("slot_unstable", P, 3)
    assert targets == ("slots",) and check is None and "허용 목록을 바꿔라" in text
    assert rp.mutation_rule("slot_unstable")[1] is not None      # G2는 그대로
    dm = DiversityManager(G, np.random.default_rng(0))
    a, b = {**P, "lineage": 0}, {**P2, "id": 1, "lineage": 1}
    dm.active = [a, b]
    dm.terminated = {0}
    assert all(dm.pick_lineage() == 1 for _ in range(10))
