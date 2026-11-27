import numpy as np
import pandas as pd
import pytest

from hte.data.build import build_arrays, write_panels
from hte.data.fundamental import daily_fundamentals
from hte.data.panels import Panels

D = pd.bdate_range("2020-01-01", periods=10)


# ---------------------------------------------------------------- 재무
def _events(rows):
    return pd.DataFrame(rows, columns=["stock_code", "rcept_dt", "x"])


def test_fundamental_visible_from_next_trading_day():
    ev = _events([("A", D[2], 1.0)])
    out = daily_fundamentals(ev, D, pd.Index(["A"]), ["x"])["x"][:, 0]
    assert np.isnan(out[:3]).all()            # 접수일 당일까지는 안 보인다
    assert (out[3:] == 1.0).all()


def test_fundamental_weekend_filing_visible_next_monday():
    sat = D[3] + pd.offsets.Week(weekday=5)   # D[3] 뒤 첫 토요일
    ev = _events([("A", sat, 1.0)])
    out = daily_fundamentals(ev, D, pd.Index(["A"]), ["x"])["x"][:, 0]
    first = D.searchsorted(sat, side="right")
    assert np.isnan(out[:first]).all() and out[first] == 1.0


def test_fundamental_latest_nan_not_overwritten_and_same_day_last_wins():
    ev = _events([("A", D[1], 1.0), ("A", D[4], np.nan),
                  ("B", D[1], 5.0), ("B", D[1] + pd.Timedelta(hours=1), 6.0)])
    out = daily_fundamentals(ev, D, pd.Index(["A", "B"]), ["x"])["x"]
    assert (out[2:5, 0] == 1.0).all() and np.isnan(out[5:, 0]).all()
    assert (out[2:, 1] == 6.0).all()


def test_fundamental_expires_after_max_age():
    ev = _events([("A", D[0], 1.0)])
    out = daily_fundamentals(ev, D, pd.Index(["A"]), ["x"], max_age_days=5)["x"][:, 0]
    age = (D - D[0]).days
    assert (out[(age > 0) & (age <= 5)] == 1.0).all()
    assert np.isnan(out[age > 5]).all()


def test_fundamental_unknown_ticker_and_out_of_range_ignored():
    ev = _events([("Z", D[1], 1.0), ("A", D[-1], 2.0)])
    out = daily_fundamentals(ev, D, pd.Index(["A"]), ["x"])["x"]
    assert np.isnan(out).all()


# ---------------------------------------------------------------- 가격·유니버스
UCFG = {"markets": ["KOSPI", "KOSDAQ"], "secugrp": ["주권"], "stock_type": ["보통주"],
        "exclude_sect_contains": ["SPAC", "관리종목"], "exclude_name_contains": ["스팩"],
        "min_listed_days": 0, "min_price": 1000, "adv_window": 2, "min_adv": 1e6,
        "require_trade": True, "exclude_days_before_delisting": 3}
CATALOG = {"version": 1, "fields": {
    "open": {"source": "price"}, "close": {"source": "price"}, "returns": {"source": "price"},
    "volume": {"source": "price"}, "trading_value": {"source": "price"}, "close_raw": {"source": "price"},
    "vwap": {"source": "price"}, "x": {"source": "fundamental"}}}


def _market(spec):
    """spec: {ticker: dict(close=[..], factor=[..], halt=[i..], name, sect, stock_type)}"""
    prices, info, adj = [], [], []
    for t, s in spec.items():
        for i, d in enumerate(D[:s.get("days", len(D))]):
            halt = i in s.get("halt", ())
            c = s["close"][i]
            v = 0 if halt else 1000
            prices.append({"date": d, "ticker": t, "name": s.get("name", t), "market": "KOSPI",
                           "open": 0 if halt else c, "high": 0 if halt else c, "low": 0 if halt else c,
                           "close": c, "volume": v, "value": v * c, "mktcap": c * 1e6, "shares": 1e6})
            info.append({"date": d, "ticker": t, "list_date": pd.Timestamp("2000-01-01"),
                         "market": "KOSPI", "secugrp": "주권", "sect": s.get("sect", ""),
                         "stock_type": s.get("stock_type", "보통주"), "name": s.get("name", t)})
            adj.append({"date": d, "ticker": t, "adj_factor": s.get("factor", [1.0] * 10)[i]})
    return pd.DataFrame(prices), pd.DataFrame(info), pd.DataFrame(adj)


@pytest.fixture
def built():
    spec = {
        # 4일째 1:2 분할: 원주가 반토막, 계수 2
        "SPLIT": {"close": [10000] * 4 + [5000] * 6, "factor": [1.0] * 4 + [2.0] * 6},
        "HALT": {"close": [5000] * 10, "halt": [5]},
        "PREF": {"close": [5000] * 10, "stock_type": "구형우선주"},
        "SPAC": {"close": [5000] * 10, "name": "가나스팩1호"},
        "CHEAP": {"close": [500] * 10},
        "DELIST": {"close": [5000] * 7 + [1000] * 3, "days": 8},    # 8일째(행 7)가 마지막 거래일
    }
    prices, info, adj = _market(spec)
    events = pd.DataFrame({"stock_code": ["SPLIT"], "rcept_dt": [D[1]], "x": [3.0]})
    return build_arrays(prices, info, adj, events, CATALOG, UCFG)


def test_adjusted_close_continuous_across_split(built):
    dates, tickers, a, _ = built
    j = tickers.get_loc("SPLIT")
    assert np.allclose(a["close"][:, j], 10000)
    assert np.allclose(a["returns"][1:, j], 0) and np.isnan(a["returns"][0, j])
    assert a["close_raw"][4, j] == 5000
    assert np.allclose(a["volume"][4:, j], 500)       # 수정거래량 = 거래량 ÷ 계수


def test_halt_day(built):
    _, tickers, a, _ = built
    j = tickers.get_loc("HALT")
    assert np.isnan(a["open"][5, j]) and np.isnan(a["vwap"][5, j])
    assert a["close"][5, j] == 5000 and a["volume"][5, j] == 0
    assert not a["has_trade"][5, j] and a["has_trade"][4, j]


def test_universe_rules(built):
    _, tickers, a, _ = built
    u = a["universe"]
    col = {t: u[:, tickers.get_loc(t)] for t in tickers}
    assert not col["PREF"].any() and not col["SPAC"].any() and not col["CHEAP"].any()
    assert not col["SPLIT"][0] and col["SPLIT"][1:].all()     # adv_window=2라 첫날은 빠진다
    assert not col["HALT"][5] and col["HALT"][4]
    # 상장폐지: 마지막 3거래일(행 5~7)은 빠지고, 수익률은 남는다
    assert col["DELIST"][1:5].all() and not col["DELIST"][5:].any()
    assert col["SPLIT"][-3:].all()                            # 패널 끝까지 있는 종목은 그대로
    j = tickers.get_loc("DELIST")
    assert np.isclose(a["returns"][7, j], -0.8) and np.isnan(a["close"][8:, j]).all()


def test_fundamental_in_build(built):
    _, tickers, a, _ = built
    x = a["x"][:, tickers.get_loc("SPLIT")]
    assert np.isnan(x[:2]).all() and (x[2:] == 3.0).all()


def test_write_and_load_roundtrip(built, tmp_path):
    dates, tickers, a, extra = built
    write_panels(tmp_path / "p", dates, tickers, a, extra, {"fields": CATALOG["fields"]})
    p = Panels(tmp_path / "p")
    assert p.shape == (10, 6) and p.dates.equals(dates)
    assert np.array_equal(np.asarray(p["close"]), a["close"], equal_nan=True)
    assert p.universe.dtype == bool
    r = p.rows(D[2], D[4])
    assert (r.start, r.stop) == (2, 5)
