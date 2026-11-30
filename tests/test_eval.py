import numpy as np
import pandas as pd
import pytest

from hte.eval.metrics import Costs, EvalData, nw_t, score, signal_corr, weekly_signal_days
from hte.eval.periods import Periods
from hte.expr.grammar import Grammar
from hte.gen.random_template import RandomTemplateGenerator

CFG = {"quantile": 0.2, "min_names": 5, "nw_lags": 2,
       "score": {"metric": "ir_net", "w_train": 0.5, "w_valid": 0.5, "gap_penalty": 0.5}}
COSTS = Costs([(pd.Timestamp("2000-01-01"), 0.002)], 0.0001, 0.001)


def _periods(gap=2):
    return Periods(pd.Timestamp("2019-12-01"),
                   {"train": (pd.Timestamp("2020-01-01"), pd.Timestamp("2020-06-30")),
                    "valid": (pd.Timestamp("2020-07-01"), pd.Timestamp("2020-12-31")),
                    "test": (pd.Timestamp("2021-01-01"), None)}, gap)


def _market(T_end="2020-12-31", N=40, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2019-12-02", T_end)
    T = len(dates)
    close = 1000 * np.exp(rng.normal(0, 0.02, (T, N)).cumsum(0))
    open_ = close * (1 + rng.normal(0, 0.003, (T, N)))
    return dates, open_, close, np.ones((T, N), bool), np.ones((T, N), bool)


def _data():
    dates, o, c, ht, u = _market()
    return EvalData(dates, o, c, ht, u, _periods(), COSTS, CFG)


def test_weekly_signal_days():
    d = pd.bdate_range("2020-01-06", periods=10)      # 월~금 2주
    assert list(weekly_signal_days(d)) == [4]          # 마지막 금요일은 다음 거래일이 없어 빠진다


def test_schedule_timing_and_gap():
    data = _data()
    dates = data.dates
    for seg in ("train", "valid"):
        sc = data.schedules[seg]
        start, end = data.periods.segments[seg]
        assert (sc.entry == sc.sig + 1).all()
        assert (dates[sc.exit] <= end).all() and (dates[sc.sig] >= start).all()
        assert (sc.exit[:-1] == sc.entry[1:]).all()      # 다음 리밸런싱 진입일에 청산
    first_valid = dates.searchsorted(data.periods.segments["valid"][0])
    assert data.schedules["valid"].sig[0] >= first_valid + data.periods.gap_days


def test_returns_halt_and_delisting():
    dates, o, c, ht, u = _market()
    p = _periods()
    base = EvalData(dates, o, c, ht, u, p, COSTS, CFG).schedules["train"]
    k = 3
    s, e = base.sig[k], base.exit[k]
    ht2 = ht.copy()
    ht2[e, 0] = False                                   # 청산일 정지 → 직전 종가
    o2, c2 = o.copy(), c.copy()
    o2[e - 2:, 1] = np.nan                              # 종목 1은 보유 중 상장폐지
    c2[e - 2:, 1] = np.nan
    ht2[e - 2:, 1] = False
    ht2[s + 1, 2] = False                               # 진입일 정지 → 매수 불가
    sc = EvalData(dates, o2, c2, ht2, u, p, COSTS, CFG).schedules["train"]
    assert np.isclose(sc.ret[k, 0], c[e - 1, 0] / o[s + 1, 0] - 1)
    assert np.isclose(sc.ret[k, 1], c[e - 3, 1] / o[s + 1, 1] - 1)
    assert np.isnan(sc.ret[k, 2])
    assert np.isclose(sc.ret[k, 3], base.ret[k, 3])


def test_metrics_with_oracle_signal():
    data = _data()
    sig = np.full(data.shape, np.nan)
    for seg in ("train", "valid"):
        sc = data.schedules[seg]
        sig[sc.sig] = sc.ret                            # 미래 수익률을 그대로 신호로 (검증용)
    m = data.metrics(sig, "train")
    assert m["ic_mean"] > 0.999 and m["excess_gross"] > 0 and m["ir_gross"] > 5
    assert m["excess_net"] < m["excess_gross"] and m["n_reb"] == len(data.schedules["train"].sig)
    neg = data.metrics(-sig, "train")
    assert neg["ic_mean"] < -0.999 and neg["excess_gross"] < 0


def test_constant_ranking_has_no_turnover():
    data = _data()
    sig = np.tile(np.arange(data.shape[1], dtype=float), (data.shape[0], 1))
    m = data.metrics(sig, "valid")
    assert m["turnover"] == 0 and np.isclose(m["cost"], (2 * 0.001 + 2 * 0.0001 + 0.002) * 52 / m["n_reb"])   # 첫 진입 비용만
    a = data.signal_at_rebalances(sig, "valid")
    assert np.isclose(signal_corr(a, a), 1.0)


def test_metrics_shape_guard_and_empty():
    data = _data()
    with pytest.raises(ValueError):
        data.metrics(np.zeros((3, 3)), "train")
    m = data.metrics(np.full(data.shape, np.nan), "train")
    assert m["n_reb"] == 0 and np.isnan(score(m, m, CFG))


def test_tax_and_nw():
    c = Costs([(pd.Timestamp("2020-01-01"), 0.003), (pd.Timestamp("2021-01-01"), 0.002)], 0, 0)
    assert list(c.tax_at(pd.DatetimeIndex(["2019-06-01", "2020-06-01", "2021-06-01"]))) == [0, 0.003, 0.002]
    x = np.random.default_rng(0).normal(0.5, 1, 400)
    assert 5 < nw_t(x, 4) < 15


def test_periods_validation():
    p = _periods()
    p.segments["valid"] = (pd.Timestamp("2020-03-01"), pd.Timestamp("2020-12-31"))
    with pytest.raises(ValueError):
        p.validate()
    Periods.load()                                       # 실제 설정은 통과


def test_random_templates_are_valid():
    g = Grammar()
    gen = RandomTemplateGenerator(g, np.random.default_rng(0))
    rng = np.random.default_rng(1)
    keys = set()
    for _ in range(200):
        t = gen.generate()
        keys.add(g.structure_key(t.expr))
        for a in g.sample_fills(t, 3, rng):
            g.fill(t, a)                                 # 모든 채우기가 검사를 통과
    assert len(keys) > 100


def test_gp_operators_produce_valid_distinct_children():
    from hte.gen.gp import GP, paths, replace
    g = Grammar()
    gp = GP(g, np.random.default_rng(0))
    pop = [(gp.random_expr(), float(i)) for i in range(10)]
    for _ in range(60):
        c = gp.offspring(pop)
        if c is not None:
            g.check(c)
    a = g.parse("ts_mean(div(close, vwap), 20)")
    assert replace(a, (0, 1), g.parse("rank(open)")).text == "ts_mean(div(close, rank(open)), 20)"
    assert len(paths(a)) == 4
    for _ in range(20):
        m = gp.point_mutation(a)
        assert m is not None and m.text != a.text


def test_llm_slot_conversion():
    from hte.gen.prompts import grammar_spec, slots_from_llm
    g = Grammar()
    s = slots_from_llm([{"name": "$F1", "kind": "field", "info_types": ["price"], "fields": [], "scales": [], "values": []},
                        {"name": "W1", "kind": "window", "info_types": [], "fields": [], "scales": ["mid"], "values": []}])
    t = g.template("ts_mean($F1, $W1)", s)
    assert t.slots["W1"].allowed == (10, 20, 60)
    spec = grammar_spec(g)
    assert all(op in spec for op in g.operators) and "operating_income_ttm" in spec


def test_periods_env_override(tmp_path, monkeypatch):
    from hte.eval.periods import PERIODS_ENV
    f = tmp_path / "p.yaml"
    f.write_text('warmup_start: "2016-01-01"\nsegments:\n  train: {start: "2018-01-01", end: "2023-12-31"}\n'
                 '  valid: {start: "2024-01-01", end: "2025-12-31"}\n  test: {start: "2026-01-01", end: null}\n'
                 'gap_days: 10\n', encoding="utf-8")
    monkeypatch.setenv(PERIODS_ENV, str(f))
    p = Periods.load()
    assert p.search_end == pd.Timestamp("2025-12-31") and p.warmup_start == pd.Timestamp("2016-01-01")
    monkeypatch.delenv(PERIODS_ENV)
    assert Periods.load().search_end == pd.Timestamp("2023-12-31")
