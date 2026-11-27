import json

import numpy as np
import pandas as pd

from hte.eval.selection import candidates_from_trials
from hte.expr.grammar import Grammar
from hte.gen.hypothesis import Hypothesis, LLMHypothesisGeneratorC

G = Grammar()


class FakeLLM:
    """정해 둔 응답을 차례로 돌려준다."""
    model = "fake"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, messages, **kw):
        self.calls.append((kw.get("tag"), messages))
        return json.dumps(self.responses.pop(0), ensure_ascii=False)


def _slot(name, kind, **kw):
    return {"name": name, "kind": kind, "info_types": kw.get("info_types", []), "fields": kw.get("fields", []),
            "scales": kw.get("scales", []), "values": kw.get("values", [])}


HYP = {"statement": "최근 수익률이 높은 종목은 이후 수익률이 낮다", "mechanism": "과잉 반응", "category": "reversal",
       "other_label": "", "info_types": ["return"], "direction": "-", "horizon": "short"}


def test_round_with_repair_and_fidelity_filter():
    good = {"expr": "ts_sum($F1, $W1)", "slots": [_slot("F1", "field", info_types=["return"]),
                                                  _slot("W1", "window", values=[3, 5, 10])]}
    outside = {"expr": "rank(div($F1, $F2))", "slots": [_slot("F1", "field", info_types=["earnings"]),
                                                        _slot("F2", "field", info_types=["size"])]}
    fixed = {"expr": "ts_mean($F1, $W1)", "slots": [_slot("F1", "field", info_types=["return"]),
                                                   _slot("W1", "window", scales=["short", "mid"])]}
    llm = FakeLLM([
        {"hypotheses": [HYP, {**HYP, "category": "nope"}]},                      # 두 번째는 형식 오류
        {"translations": [{"hypothesis_id": 0, "templates": [good, outside]}]},  # outside: 정보 유형 밖
        {"translations": [{"hypothesis_id": 0, "templates": [fixed]}]},          # 수정본
        {"scores": [{"index": 0, "score": 5, "reason": "ok"}, {"index": 1, "score": 2, "reason": "다름"}]},
    ])
    gen = LLMHypothesisGeneratorC(G, llm, min_combinations=3)
    hyps, pairs = gen.round(2, [], set(), 1, ["reversal", "momentum"], seed=0)
    assert len(hyps) == 1 and hyps[0].sign == -1
    assert gen.stats.tmpl_valid_first == 1 and gen.stats.tmpl_valid_after_repair == 1
    assert len(pairs) == 1 and pairs[0].template.text == "ts_sum($F1, $W1)" and gen.stats.fidelity_dropped == 1
    repair_msg = llm.calls[2][1][-1]["content"]
    assert "정보 유형" in repair_msg and "hypothesis_id 0" in repair_msg


def test_horizon_rule():
    gen = LLMHypothesisGeneratorC(G, FakeLLM([]), min_combinations=1)
    h = Hypothesis(0, "s", "m", "momentum", "", ["price"], "+", "long", 1)
    ok = G.template("ts_pct($F1, $W1)", {"F1": {"info_types": ["price"]}, "W1": {"scales": ["long"]}})
    gen._check_rules(h, ok)
    bad = G.template("ts_pct($F1, $W1)", {"F1": {"info_types": ["price"]}, "W1": {"scales": ["short"]}})
    try:
        gen._check_rules(h, bad)
        raise AssertionError("시간 척도 규칙을 통과하면 안 된다")
    except ValueError as e:
        assert "시간 척도" in str(e)
    no_window = G.template("rank($F1)", {"F1": {"info_types": ["price"]}})
    gen._check_rules(h, no_window)                 # 윈도우가 없으면 규칙 없음


def test_selection_groups_by_sign_and_keeps_hypothesis():
    rows = [{"trial": i, "template": "rank($F1)", "slots": {"F1": {"info_types": ["size"]}}, "structure_key": "rank(F)",
             "expr": f"rank(x{i})", "score": s, "sign": sg, "hypothesis": {"id": 0} if sg == -1 else None}
            for i, (s, sg) in enumerate([(0.1, 1), (0.3, 1), (0.5, -1), (0.7, -1)])]
    c = candidates_from_trials(pd.DataFrame(rows))
    assert len(c) == 2
    neg = c[c["sign"] == -1].iloc[0]
    assert np.isclose(neg["score"], 0.6) and neg["hypothesis"] == {"id": 0}
