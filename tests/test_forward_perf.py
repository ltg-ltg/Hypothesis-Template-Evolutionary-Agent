"""전진 성과 집계: 평가기(EvalData.metrics)와 같은 계산인지, 상태·미실현·매수 불가 처리."""
import bottleneck as bn
import numpy as np
import pandas as pd
import pytest

from hte.eval.metrics import EvalData
from hte.run.forward_perf import Market, realize, summarize, verdict
from tests.test_eval import CFG, COSTS, _market, _periods


def _setup(seed=0):
    dates, o, c, ht, u = _market(seed=seed)
    rng = np.random.default_rng(seed + 1)
    ht = ht.copy()
    ht[rng.random(ht.shape) < 0.03] = False                       # 가끔 거래정지 (진입일 매수 불가 포함)
    tickers = pd.Index([f"T{i:03d}" for i in range(o.shape[1])])
    data = EvalData(dates, o, c, ht, u, _periods(), COSTS, CFG)
    mkt = Market(dates, tickers, o, c, ht, u, COSTS)
    sig = rng.normal(size=o.shape).astype(np.float32)
    return data, mkt, tickers, sig


def _records_like_eval(data, tickers, sig, seg="train"):
    """평가기의 상위 분위 정의 그대로 기록을 만든다 (진입일 매수 가능 종목 중 백분위 > 1 − q)."""
    sc = data.schedules[seg]
    s = np.where(np.isfinite(sc.ret), sig[sc.sig].astype(np.float64), np.nan)
    n = np.isfinite(s).sum(1)
    pct = bn.nanrankdata(s, axis=1) / n[:, None]
    recs = []
    for i, row in enumerate(sc.sig):
        top = np.flatnonzero(np.isfinite(s[i]) & (pct[i] > 1 - CFG["quantile"]))
        recs.append({"signal_date": str(data.dates[row].date()), "status": "valid",
                     "entry_date": str(data.dates[row + 1].date()),
                     "holdings": [{"ticker": tickers[j]} for j in top]})
    return recs


def test_matches_evaluator_excess_net():
    data, mkt, tickers, sig = _setup()
    _, series = data.metrics(sig, "train", return_series=True)
    df = realize(_records_like_eval(data, tickers, sig), mkt)
    got = df[df.realized].set_index(pd.to_datetime(df[df.realized]["entry_date"]))["excess_net"]
    assert len(series) > 10
    np.testing.assert_allclose(got.loc[series.index].to_numpy(), series["excess_net"].to_numpy(), rtol=1e-9, atol=1e-12)


def test_halted_at_entry_dropped_and_turnover_chain():
    data, mkt, tickers, sig = _setup(seed=3)
    allrecs = _records_like_eval(data, tickers, sig)
    # 진입일에 정지 종목이 있는 주를 둘째 기록으로 두고, 그 종목을 끼워 넣는다
    def halted_at(r):
        si = mkt.dates.get_loc(pd.Timestamp(r["signal_date"]))
        return np.flatnonzero(~mkt.traded[si + 1])
    i = next(i for i in range(1, len(allrecs) - 2) if len(halted_at(allrecs[i])))
    recs = allrecs[i - 1:i + 3]
    recs[1]["holdings"].append({"ticker": tickers[halted_at(recs[1])[0]]})
    recs[2]["status"] = "late"                                     # 집계 제외, 다음 주 회전율은 현금에서 시작
    df = realize(recs, mkt)
    assert df.loc[1, "n_bought"] == df.loc[1, "n_holdings"] - 1
    assert df.loc[0, "turnover"] == pytest.approx(1.0)
    assert df.loc[1, "turnover"] < 1.0
    assert df.loc[3, "turnover"] == pytest.approx(1.0)             # 직전 주가 late라서
    s = summarize(df)
    assert s["valid_realized_weeks"] == 3 and s["by_status"] == {"valid": 3, "late": 1}


def test_pending_and_missed():
    data, mkt, tickers, sig = _setup()
    last_sig = mkt.dates[mkt.sig_days[-1]]
    recs = [{"signal_date": str(last_sig.date()), "status": "valid", "entry_date": "x",
             "holdings": [{"ticker": tickers[0]}]},
            {"signal_date": "2020-12-31", "status": "missed", "reason": "test"}]
    df = realize(recs, mkt)
    assert not df.realized.any()
    assert summarize(df)["valid_realized_weeks"] == 0


def test_verdict_rule():
    assert verdict(51, 3.0).startswith("판정 전")
    assert "52주" in verdict(60, 3.0)
    assert verdict(104, 1.65) == "확인"
    assert verdict(104, 0.0) == "실패"
    assert verdict(104, 1.0).startswith("보류")
    assert verdict(156, 1.0) == "확인 안 됨"
    assert verdict(156, 2.0) == "확인"
