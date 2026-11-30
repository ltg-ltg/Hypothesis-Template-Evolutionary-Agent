"""재무 이벤트 → (날짜 × 종목) 매트릭스.

입력: fundamental_events.parquet (hte.ingest.fund_events가 만든 것. 2026-11-30 전에는 kr_quant_machine)
    한 행 = 회사의 공시 접수일 하나. 그날까지 접수된 공시만으로 계산한 최신 회계기간의 필드 값.
    정정본이 들어오면 그 접수일에 새 행이 생긴다.

규칙 (룩어헤드 방지)
- 접수일 **다음** 거래일부터 보인다 (장 마감 뒤 공시가 있으므로).
- 같은 날 보이기 시작하는 이벤트가 여럿이면 가장 늦게 접수된 것.
- 최신 이벤트의 값이 NaN이면 NaN이다. 이전 이벤트의 값으로 덮지 않는다 (그 시점에 값이 없다는 뜻).
- 접수일에서 max_age_days가 지나면 NaN (공시가 끊긴 종목의 오래된 값이 남지 않게).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MAX_AGE_DAYS = 190   # 분기 보고서 두 번을 놓치면 값이 사라지는 길이


def daily_fundamentals(events: pd.DataFrame, dates: pd.DatetimeIndex, tickers: pd.Index,
                       fields: list[str], max_age_days: int = MAX_AGE_DAYS) -> dict[str, np.ndarray]:
    """{필드: float32 (len(dates) × len(tickers))}. dates는 거래일 오름차순."""
    T, N = len(dates), len(tickers)
    ev = events[events["stock_code"].notna()]
    col = tickers.get_indexer(ev["stock_code"].astype(str))
    rcept = pd.to_datetime(ev["rcept_dt"]).to_numpy("datetime64[ns]")
    pos = dates.searchsorted(rcept, side="right")          # 접수일보다 뒤인 첫 거래일
    keep = (col >= 0) & (pos < T)
    ev, col, rcept, pos = ev[keep], col[keep], rcept[keep], pos[keep]
    if len(ev) == 0:
        return {name: np.full((T, N), np.nan, dtype=np.float32) for name in fields}

    # (보이는 날, 종목, 접수일) 순으로 정렬하고 같은 (날, 종목)은 마지막 것만 남긴다.
    # 이렇게 정렬하면 이벤트 번호가 종목마다 시간 순으로 커지므로 누적 최대값이 곧 "최신 이벤트"다.
    order = np.lexsort((np.arange(len(ev)), rcept, col, pos))
    ev, col, rcept, pos = ev.iloc[order], col[order], rcept[order], pos[order]
    last = np.append((pos[1:] != pos[:-1]) | (col[1:] != col[:-1]), True)
    ev, col, rcept, pos = ev[last], col[last], rcept[last], pos[last]

    eid = np.full((T, N), -1, dtype=np.int64)
    eid[pos, col] = np.arange(len(ev))
    np.maximum.accumulate(eid, axis=0, out=eid)
    has = eid >= 0
    safe = np.where(has, eid, 0)
    age = dates.to_numpy("datetime64[ns]")[:, None] - rcept[safe]
    visible = has & (age <= np.timedelta64(max_age_days, "D"))

    out = {}
    for name in fields:
        vals = ev[name].to_numpy(dtype=np.float64)
        out[name] = np.where(visible, vals[safe], np.nan).astype(np.float32)
    return out
