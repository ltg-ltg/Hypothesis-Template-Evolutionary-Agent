"""재무 필드 이벤트: TTM, 증가율, 정정본의 시점 처리, 연결/별도 선택. (일별 변환은 tests/test_data.py)"""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from hte.ingest.fund_events import build_events

Q_ENDS = {1: (3, 31), 2: (6, 30), 3: (9, 30), 4: (12, 31)}


def row(account, year, fq, rcept_dt, value, value_q=np.nan, fs_div="CFS", rcept_no=None, corp="C1"):
    m, d = Q_ENDS[fq]
    return {"corp_code": corp, "stock_code": "000010", "fs_div": fs_div, "account": account,
            "kind": "flow" if account == "revenue" else "stock",
            "fiscal_start": date(year, 1, 1), "period_end": date(year, m, d), "fq": fq, "months": fq * 3,
            "rcept_no": rcept_no or rcept_dt.replace("-", "") + "000001", "rcept_dt": rcept_dt,
            "own_filing": True, "value": float(value), "value_q": float(value_q),
            "q_source": None, "concept": "x"}


def base_rows():
    """2022년 분기 매출 100·110·120·130, 2023년 1~2분기 150·160. 자산은 분기마다 +100."""
    rows, cum = [], 0
    filed = {(2022, 1): "2022-05-15", (2022, 2): "2022-08-14", (2022, 3): "2022-11-14",
             (2022, 4): "2023-03-20", (2023, 1): "2023-05-15", (2023, 2): "2023-08-14"}
    q = {(2022, 1): 100, (2022, 2): 110, (2022, 3): 120, (2022, 4): 130, (2023, 1): 150, (2023, 2): 160}
    for i, ((year, fq), dt) in enumerate(filed.items()):
        cum = q[(year, fq)] if fq == 1 else cum + q[(year, fq)]
        rows.append(row("revenue", year, fq, dt, cum, q[(year, fq)]))
        rows.append(row("assets", year, fq, dt, 1000 + 100 * i))
    return rows


def events_of(rows):
    return build_events(pd.DataFrame(rows), save=False).set_index("rcept_dt")


def test_ttm_and_growth():
    ev = events_of(base_rows())
    assert np.isnan(ev.loc[date(2022, 11, 14), "revenue_ttm"])          # 전년 값이 아직 없다
    assert ev.loc[date(2023, 3, 20), "revenue_ttm"] == 460              # 사업보고서: 연간 그대로
    assert ev.loc[date(2023, 5, 15), "revenue_ttm"] == 460 + 150 - 100  # 연간 + 당기 누적 − 전년 누적
    assert ev.loc[date(2023, 8, 14), "revenue_ttm"] == 460 + 310 - 210
    assert ev.loc[date(2023, 8, 14), "revenue_q"] == 160
    assert ev.loc[date(2023, 8, 14), "revenue_q_yoy"] == pytest.approx(160 / 110 - 1)
    assert ev.loc[date(2023, 5, 15), "assets"] == 1400
    assert ev.loc[date(2023, 5, 15), "assets_yoy"] == pytest.approx(1400 / 1000 - 1)
    assert ev.loc[date(2023, 8, 14), "fq"] == 2 and ev.loc[date(2023, 8, 14), "fs_div"] == "CFS"


def test_amendment_only_from_its_date():
    rows = base_rows()
    # 2022 사업보고서를 2023-06-10에 정정: 연간 매출 460 → 400
    rows.append(row("revenue", 2022, 4, "2023-06-10", 400, 70))
    ev = events_of(rows)
    assert ev.loc[date(2023, 5, 15), "revenue_ttm"] == 510              # 정정 전에는 옛 값
    assert ev.loc[date(2023, 6, 10), "revenue_ttm"] == 400 + 150 - 100  # 정정일에 새 행
    assert ev.loc[date(2023, 6, 10), "period_end"] == date(2023, 3, 31)  # 최신 기간은 그대로
    assert ev.loc[date(2023, 8, 14), "revenue_ttm"] == 400 + 310 - 210


def test_same_day_amendment_last_wins():
    rows = base_rows()
    rows.append(row("assets", 2023, 2, "2023-08-14", 9999, rcept_no="20230814000002"))
    assert events_of(rows).loc[date(2023, 8, 14), "assets"] == 9999


def test_separate_fallback():
    rows = [dict(r, fs_div="OFS") for r in base_rows()]
    ev = events_of(rows)
    assert ev.loc[date(2023, 5, 15), "fs_div"] == "OFS"
    assert ev.loc[date(2023, 5, 15), "revenue_ttm"] == 510
    # 최신 기간만 연결이 생기면 연결을 쓰고, 연결 전년 값이 없으니 TTM은 빈다
    rows.append(row("revenue", 2023, 3, "2023-11-14", 480, 170, fs_div="CFS"))
    ev = events_of(rows)
    assert ev.loc[date(2023, 11, 14), "fs_div"] == "CFS"
    assert ev.loc[date(2023, 11, 14), "revenue_q"] == 170
    assert np.isnan(ev.loc[date(2023, 11, 14), "revenue_ttm"])
