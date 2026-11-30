"""기업 이벤트와 수정계수 ([1]). 거래소 기준가로 만든다.

    python -m hte.ingest.krx_adjust

일별매매정보의 "대비"는 전일 종가가 아니라 **기준가** 대비다. 기준가 = 종가 − 대비.
분할·병합·권리락·감자가 있는 날은 거래소가 기준가를 조정하므로, 기준가 ≠ 전일 종가인 날이 곧 기업 이벤트다.
(2026-11-16 확인: 삼성전자 2018-05-04 액면분할. 전일 종가 2,650,000, 기준가 53,000.)

- 수정계수는 **앞에서부터 누적**한다: 첫날 1, 이벤트일에 × (전일 종가 / 기준가).
  수정주가 = 원주가 × adj_factor. 뒤에 이벤트가 생겨도 과거 계수는 바뀌지 않는다 (PIT).
  수정주가 수익률은 종가 / 기준가 − 1과 같다.
- 현금배당은 기준가에 반영되지 않는다. 따라서 수정주가는 배당을 뺀 가격 수익률이다.
- 종목기본정보의 액면가·상장주식수 변화는 이벤트 분류와 교차 확인에 쓴다 ([1.5]).

산출물
- data/clean/corp_actions.parquet  date, ticker, name, prev_close, base, ratio, kind, parval_prev, parval, shares_prev, shares
- data/clean/adj_factors.parquet   date, ticker, adj_factor
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .krx_clean import CLEAN

CORP_ACTIONS = CLEAN / "corp_actions.parquet"
ADJ_FACTORS = CLEAN / "adj_factors.parquet"


def price_ratios(prices: pd.DataFrame) -> pd.DataFrame:
    """종목·날짜별 prev_close, base, ratio(= prev_close / base). 이벤트가 없으면 ratio 1."""
    df = prices[["date", "ticker", "name", "close", "change"]].sort_values(["ticker", "date"], kind="stable")
    df = df.reset_index(drop=True)
    close = df["close"].astype(float)
    df["prev_close"] = close.groupby(df["ticker"]).shift(1)
    df["base"] = close - df["change"].astype(float)
    ok = df["prev_close"].gt(0) & df["base"].gt(0) & close.gt(0)
    df["ratio"] = np.where(ok, df["prev_close"] / df["base"], 1.0)
    return df


def classify(row) -> str:
    """액면가·주식수 변화로 이벤트 종류를 추정한다. 참고용이고 수정계수 계산에는 쓰지 않는다."""
    par_changed = pd.notna(row.parval) and pd.notna(row.parval_prev) and row.parval != row.parval_prev
    if par_changed:
        return "split" if row.ratio > 1 else "reverse_split"
    if row.ratio > 1:
        return "ex_rights"            # 유·무상증자 권리락, 주식배당락 등 (기준가 하락)
    return "capital_reduction_or_merge"   # 감자·병합 뒤 거래 재개 등 (기준가 상승)


def build(prices: pd.DataFrame | None = None, share_info: pd.DataFrame | None = None,
          write: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    prices = pd.read_parquet(CLEAN / "prices") if prices is None else prices
    share_info = pd.read_parquet(CLEAN / "share_info") if share_info is None else share_info
    df = price_ratios(prices)
    df["adj_factor"] = df.groupby("ticker")["ratio"].cumprod()
    factors = df[["date", "ticker", "adj_factor"]].sort_values(["date", "ticker"]).reset_index(drop=True)

    events = df.loc[df["ratio"] != 1.0, ["date", "ticker", "name", "prev_close", "base", "ratio"]].copy()
    info = share_info[["date", "ticker", "parval", "shares"]].sort_values(["ticker", "date"], kind="stable")
    info = info.assign(parval=info["parval"].astype(float), shares=info["shares"].astype(float))
    info["parval_prev"] = info.groupby("ticker")["parval"].shift(1)
    info["shares_prev"] = info.groupby("ticker")["shares"].shift(1)
    events = events.merge(info, on=["date", "ticker"], how="left")
    events["kind"] = [classify(r) for r in events.itertuples()] if len(events) else []
    events = events[["date", "ticker", "name", "prev_close", "base", "ratio", "kind",
                     "parval_prev", "parval", "shares_prev", "shares"]].sort_values(["date", "ticker"])
    events = events.reset_index(drop=True)
    if write:
        events.to_parquet(CORP_ACTIONS, index=False)
        factors.to_parquet(ADJ_FACTORS, index=False)
    return events, factors


if __name__ == "__main__":
    ev, fa = build()
    print("이벤트", len(ev), ev["kind"].value_counts().to_dict(), "/ 계수 행", len(fa))
