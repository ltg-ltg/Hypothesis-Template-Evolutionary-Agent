import numpy as np
import pandas as pd
import pytest

import hte.eval.template_eval as te
from hte.eval.selection import candidates_from_trials
from hte.expr.grammar import Grammar
from hte.expr.nodes import ExprError
from hte.gen.freeform import FreeformGenerator
from hte.gen.hypothesis import LLMHypothesisGeneratorC
from tests.test_method_c import FakeLLM
from tests.test_staged_k import _Data, _Ev

G = Grammar()


def test_perturb_windows_only_windows_and_bounds():
    node = G.parse("mul(div(ts_mean(close, 20), close), 2)")
    vs = te.perturb_windows(node, G, 4, np.random.default_rng(0))
    assert sorted(v.text for v in vs) == sorted(f"mul(div(ts_mean(close, {w}), close), 2)" for w in (18, 19, 21, 22))
    # 재무 필드 윈도우 하한 60: 58·59는 버린다
    fnode = G.parse("ts_mean(revenue_ttm, 60)")
    assert sorted(te._windows(v)[0] for v in te.perturb_windows(fnode, G, 4, np.random.default_rng(0))) == [61, 62]
    # 윈도우 둘: 서로 다르고 원래와 다르다
    two = G.parse("sub(ts_mean(close, 10), ts_mean(close, 60))")
    vs = te.perturb_windows(two, G, 4, np.random.default_rng(1))
    assert len({v.text for v in vs}) == 4 and two.text not in {v.text for v in vs}
    assert te.perturb_windows(G.parse("rank(div(close, open))"), G, 4, np.random.default_rng(0)) == []


def test_evaluate_expr_median_and_logging(monkeypatch, tmp_path):
    from hte.eval.trials import TrialLog
    vals = iter([0.1, 0.5, 0.2, 0.4, 0.3])
    monkeypatch.setattr(te, "score", lambda mt, mv, cfg: next(vals))
    tl = TrialLog("ff", "G", tmp_path)
    r = te.evaluate_expr(G.parse("ts_mean(close, 20)"), G, _Ev(), _Data(), {"k": 5}, np.random.default_rng(0), tl)
    assert r["n_fills"] == 5 and r["score"] == pytest.approx(0.3) and r["template"] == "ts_mean(close, 20)"
    rows = pd.read_json(tl.path, lines=True)
    assert list(rows["fill_kind"]) == ["original"] + ["perturbed"] * 4 and set(rows["path"]) == {"freeform"}
    with pytest.raises(ExprError):
        te.evaluate_expr(G.parse("rank(div(close, open))"), G, _Ev(), _Data(), {"k": 5}, np.random.default_rng(0))


def test_candidates_freeform_kind():
    tr = pd.DataFrame([
        {"trial": 0, "template": "ts_mean(close, 20)", "slots": {}, "structure_key": "s", "expr": "ts_mean(close, 20)",
         "score": 0.3, "sign": 1, "path": "freeform", "hypothesis": {"post_hoc": True}},
        {"trial": 1, "template": "ts_mean(close, 20)", "slots": {}, "structure_key": "s", "expr": "ts_mean(close, 21)",
         "score": 0.1, "sign": 1, "path": "freeform", "hypothesis": {"post_hoc": True}},
        {"trial": 2, "template": "ts_mean($F1, $W1)", "slots": {"F1": {}}, "structure_key": "s", "expr": "ts_mean(open, 5)",
         "score": 0.2, "sign": 1, "path": None, "hypothesis": {}}])
    c = candidates_from_trials(tr).set_index("template")
    assert c.loc["ts_mean(close, 20)", "kind"] == "freeform" and c.loc["ts_mean(close, 20)", "n_fills"] == 2
    assert c.loc["ts_mean($F1, $W1)", "kind"] == "template"


def test_freeform_generator_checks_and_repairs():
    cgen = LLMHypothesisGeneratorC(G, FakeLLM([]), min_combinations=1)
    ok = {"expr": "div(close, ts_mean(close, 40))", "rationale": "단기 과열", "category": "reversal", "other_label": ""}
    llm = FakeLLM([{**ok, "expr": "ts_mean($F1, $W1)"}, ok,                     # 슬롯 → 수정
                   {**ok, "expr": "rank(div(close, open))"}, {**ok, "expr": "rank(div(open, close))"},   # 윈도우 없음 ×2 → 실패
                   ok, {**ok, "expr": "div(close, ts_mean(close, 41))"}])       # 중복 → 수정
    cgen.llm = llm
    ff = FreeformGenerator(cgen, n_perturb=4, min_variants=2)
    ff.llm = llm
    h, t = ff.generate([], "", 1, 0)
    assert t.text == "div(close, ts_mean(close, 40))" and not t.slots and h.direction == "+" and h.horizon == "mid"
    assert h.info_types == ["price"]
    assert ff.generate([], "", 1, 0) is None
    h2, t2 = ff.generate([], "", 1, 0)
    assert t2.text.endswith("41))") and h2.id == h.id + 1
    assert ff.stats["valid_after_repair"] == 2 and ff.stats["invalid"] == 1
