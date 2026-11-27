import numpy as np
import pandas as pd
import pytest

from hte.expr.evaluate import Evaluator
from hte.expr.grammar import Grammar
from hte.expr.nodes import ExprError
from hte.expr.ops import Ops

G = Grammar()


# ---------------------------------------------------------------- 파서
@pytest.mark.parametrize("text", [
    "ts_mean(div(close, vwap), 20)",
    "rank(ts_corr(close, volume, 10))",
    "sub(rank(div(operating_income_ttm, market_cap)), 0.5)",
    "ts_rank(div($F1, ts_mean($F1, $W1)), $W2)",
])
def test_parse_roundtrip(text):
    assert G.parse(text).text == text


@pytest.mark.parametrize("text, msg", [
    ("ts_maen(close, 5)", "비슷한 이름: ts_mean"),
    ("rank(clos)", "비슷한 이름: close"),
    ("ts_mean(close)", "인자 2개"),
    ("ts_mean(close, 2.5)", "윈도우"),
    ("ts_mean(close, 20", "닫는 괄호"),
    ("rank(3)", "binary"),
    ("add(1, 2)", "모두 상수"),
    ("rank(close) x", "더 있다"),
    ("ts_mean", "괄호와 인자"),
])
def test_parse_errors_are_explanatory(text, msg):
    with pytest.raises(ExprError, match=msg):
        G.parse(text)


# ---------------------------------------------------------------- 검사
def test_units():
    assert G.check(G.parse("div(close, vwap)")) == ()
    with pytest.raises(ExprError, match="단위가 다르다"):
        G.check(G.parse("add(close, volume)"))
    with pytest.raises(ExprError, match="단위 지수"):
        G.check(G.parse("mul(mul(trading_value, trading_value), trading_value)"))
    # 상수는 무차원이라 무차원 값에만 더할 수 있다
    G.check(G.parse("sub(rank(close), 0.5)"))
    with pytest.raises(ExprError, match="단위가 다르다"):
        G.check(G.parse("add(close, 1)"))


def test_window_limits():
    with pytest.raises(ExprError, match="하한 60"):
        G.check(G.parse("ts_mean(equity, 20)"))                    # 재무 필드만 → 60 이상
    G.check(G.parse("ts_mean(div(equity, market_cap), 20)"))       # 가격이 섞이면 괜찮다
    with pytest.raises(ExprError, match="하한 5"):
        G.check(G.parse("ts_std(close, 3)"))
    with pytest.raises(ExprError, match="필드 하나"):
        G.check(G.parse("close"))


# ---------------------------------------------------------------- 템플릿
def test_template_slots_and_window_filter():
    t = G.template("ts_rank(div($F1, ts_mean($F1, $W1)), $W2)",
                   {"F1": {"info_types": ["volume"]}, "W1": {"scales": ["short", "mid"]},
                    "W2": {"values": [1, 3, 5, 10]}})
    assert t.slots["F1"].allowed == ("volume",)
    assert t.slots["W1"].allowed == (3, 5, 10, 20, 60)       # ts_mean 최소 3 → 1 제외
    assert t.slots["W2"].allowed == (5, 10)                   # ts_rank 최소 5
    t2 = G.template("ts_mean($F1, $W1)", {"F1": {"info_types": ["balance"]}, "W1": {"scales": ["mid", "long"]}})
    assert t2.slots["W1"].allowed == (60, 120, 250)           # 재무 하한
    with pytest.raises(ExprError, match="모두 하한"):
        G.template("ts_mean($F1, $W1)", {"F1": {"info_types": ["balance"]}, "W1": {"scales": ["short"]}})


def test_template_errors():
    with pytest.raises(ExprError, match="단위가 다른 필드"):
        G.template("sub($F1, ts_mean(close, $W1))", {"F1": {"fields": ["close", "volume"]}, "W1": {"values": [5]}})
    # 결과가 단위와 무관하면 섞여도 된다
    t = G.template("div($F1, ts_mean($F1, $W1))", {"F1": {"info_types": ["volume", "liquidity"]},
                                                     "W1": {"values": [20]}})
    assert set(t.slots["F1"].allowed) == {"volume", "trading_value"}
    with pytest.raises(ExprError, match="허용 목록이 없는"):
        G.template("rank($F1)", {})
    with pytest.raises(ExprError, match="쓰이지 않은"):
        G.template("rank($F1)", {"F1": {"fields": ["close"]}, "W9": {"values": [5]}})
    with pytest.raises(ExprError, match="모르는 정보 유형"):
        G.template("rank($F1)", {"F1": {"info_types": ["pricee"]}})


def test_fills():
    t = G.template("div(ts_mean($F1, $W1), ts_mean($F2, $W1))",
                   {"F1": {"info_types": ["price"]}, "F2": {"info_types": ["price"]}, "W1": {"scales": ["mid"]}})
    ref = G.reference_fill(t)
    assert ref["F1"] == "close" and ref["F2"] != "close" and ref["W1"] == 20
    fills = G.sample_fills(t, 5, np.random.default_rng(0))
    assert fills[0] == ref and len(fills) == 5
    assert len({tuple(sorted(f.items())) for f in fills}) == 5
    assert all(f["F1"] != f["F2"] for f in fills)
    node = G.fill(t, fills[1])
    assert not node.is_template and "$" not in node.text
    with pytest.raises(ExprError, match="허용 목록 밖"):
        G.fill(t, {**ref, "W1": 7})


def test_structure_key_and_canonical():
    a = G.parse("add(rank(close), rank(volume))")
    b = G.parse("add(rank(volume), rank(close))")
    assert G.alpha_id(a) == G.alpha_id(b)
    t = G.template("ts_mean($F1, $W1)", {"F1": {"info_types": ["price"]}, "W1": {"scales": ["mid"]}})
    assert G.structure_key(t.expr) == G.structure_key(G.parse("ts_mean(vwap, 60)")) == "ts_mean(F,W)"
    assert G.structure_key(G.parse("ts_mean(vwap, 60)")) != G.structure_key(G.parse("ts_std(vwap, 60)"))


# ---------------------------------------------------------------- 연산자 값
RNG = np.random.default_rng(1)
X = RNG.normal(size=(80, 15)) * 10 + 100
X[RNG.random(X.shape) < 0.1] = np.nan
Y = X * 0.5 + RNG.normal(size=X.shape) * 5
OPS = Ops(0.8, 3)


def _mp(w):
    return OPS.mp(w)


@pytest.mark.parametrize("w", [3, 5, 20])
def test_ts_ops_match_pandas(w):
    df = pd.DataFrame(X)
    r = df.rolling(w, min_periods=_mp(w))
    np.testing.assert_allclose(OPS.ts_mean(X, w), r.mean(), equal_nan=True)
    np.testing.assert_allclose(OPS.ts_sum(X, w), r.sum(), equal_nan=True)
    np.testing.assert_allclose(OPS.ts_std(X, w), r.std(ddof=0), equal_nan=True, rtol=1e-6)
    np.testing.assert_allclose(OPS.ts_min(X, w), r.min(), equal_nan=True)
    np.testing.assert_allclose(OPS.ts_max(X, w), r.max(), equal_nan=True)
    both = pd.DataFrame(np.where(np.isfinite(Y), X, np.nan)).rolling(w, min_periods=_mp(w)).corr(
        pd.DataFrame(np.where(np.isfinite(X), Y, np.nan)))
    np.testing.assert_allclose(OPS.ts_corr(X, Y, w), both, equal_nan=True, atol=1e-8)


def _ref_rank(x, w, mp):
    out = np.full_like(x, np.nan)
    for t in range(len(x)):
        for j in range(x.shape[1]):
            win = x[max(0, t - w + 1):t + 1, j]
            v = win[np.isfinite(win)]
            if np.isnan(x[t, j]) or len(v) < mp:
                continue
            n = len(v)
            r = (v < x[t, j]).sum() + ((v == x[t, j]).sum() - 1) / 2   # 0부터의 평균 순위
            out[t, j] = r / (n - 1) if n > 1 else 0.5
    return out


def _ref_decay(x, w, mp):
    out = np.full_like(x, np.nan)
    wts = np.arange(1, w + 1, dtype=float)
    for t in range(len(x)):
        for j in range(x.shape[1]):
            lo = max(0, t - w + 1)
            win, ww = x[lo:t + 1, j], wts[w - (t + 1 - lo):]
            ok = np.isfinite(win)
            if np.isnan(x[t, j]) or ok.sum() < mp:
                continue
            out[t, j] = (win[ok] * ww[ok]).sum() / ww[ok].sum()
    return out


@pytest.mark.parametrize("w", [5, 10])
def test_ts_rank_and_decay(w):
    np.testing.assert_allclose(OPS.ts_rank(X, w), _ref_rank(X, w, _mp(w)), equal_nan=True)
    np.testing.assert_allclose(OPS.ts_decay(X, w), _ref_decay(X, w, _mp(w)), equal_nan=True, rtol=1e-9)


def test_elementwise_and_cs():
    np.testing.assert_allclose(OPS.ts_pct(X, 2), (X - np.roll(X, 2, 0)) / np.abs(np.roll(X, 2, 0))
                               * np.where(np.arange(80)[:, None] >= 2, 1, np.nan), equal_nan=True)
    z = np.array([[0.0, 1.0, -2.0]])
    assert np.isnan(OPS.div(z, z)[0, 0]) and np.isnan(OPS.log(z)[0, 0]) and np.isnan(OPS.log(z)[0, 2])
    np.testing.assert_allclose(OPS.rank(X), pd.DataFrame(X).rank(axis=1, pct=True), equal_nan=True)
    np.testing.assert_allclose(OPS.zscore(X), pd.DataFrame(X).sub(np.nanmean(X, 1), axis=0)
                               .div(np.nanstd(X, 1), axis=0), equal_nan=True)


def test_ts_std_constant_is_zero():
    c = np.full((30, 2), 1e12)
    assert (OPS.ts_std(c, 10)[10:] == 0).all()
    assert np.isnan(OPS.ts_zscore(c, 10)).all()


# ---------------------------------------------------------------- 평가기
def _fake_fields(T=120, N=30, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for name in G.fields:
        a = np.exp(rng.normal(size=(T, N)).cumsum(0) * 0.05) * rng.uniform(1, 100, N)
        if G.is_fundamental(name):
            a = np.repeat(a[::60], 60, axis=0)[:T]
        a[rng.random(a.shape) < 0.05] = np.nan
        out[name] = a
    uni = rng.random((T, N)) > 0.2
    return out, uni


EXPRS = [
    "ts_mean(div(close, vwap), 20)", "ts_std(returns, 10)", "ts_rank(volume, 20)", "ts_delta(close, 5)",
    "ts_corr(close, volume, 10)", "ts_decay(returns, 5)", "ts_zscore(trading_value, 20)", "ts_pct(close, 20)",
    "rank(ts_max(high, 10))", "zscore(slog(net_income_ttm))", "ts_min(low, 5)", "ts_sum(returns, 5)",
    "ts_mean(rank(div(equity, market_cap)), 10)", "sub(rank(ts_delay(close, 3)), 0.5)",
]


@pytest.mark.parametrize("text", EXPRS)
def test_no_lookahead(text):
    """앞부분만 잘라 계산한 값 = 전체로 계산한 값의 앞부분."""
    fields, uni = _fake_fields()
    node = G.parse(text)
    full = Evaluator(G, fields, uni).evaluate(node)
    for cut in (40, 77):
        part = Evaluator(G, {k: v[:cut] for k, v in fields.items()}, uni[:cut]).evaluate(node)
        np.testing.assert_array_equal(part, full[:cut])


def test_evaluator_masks_universe_and_caches():
    fields, uni = _fake_fields()
    ev = Evaluator(G, fields, uni)
    s = ev.evaluate(G.parse("rank(ts_mean(close, 5))"))
    assert np.isnan(s[~uni]).all() and s.dtype == np.float32
    n = ev.n_computed
    ev.evaluate(G.parse("zscore(ts_mean(close, 5))"))
    assert ev.n_computed == n + 1          # ts_mean(close, 5)는 캐시에서


def test_mixed_source_slot_skips_invalid_fills():
    """가격·재무 필드가 섞인 슬롯: 재무 필드 + 짧은 윈도우 조합은 건너뛴다."""
    t = G.template("ts_rank($F1, $W1)", {"F1": {"fields": ["assets", "market_cap"]}, "W1": {"values": [10, 20, 120]}})
    fills = G.sample_fills(t, 6, np.random.default_rng(0))
    assert fills and all(G.valid_fill(t, f) for f in fills)
    assert {"F1": "assets", "W1": 10} not in fills and {"F1": "assets", "W1": 120} in fills
    assert len(fills) == 4                       # 유효 조합 전부 (6개 중 2개 무효)
