"""전진 성과 집계 (docs/roadmap.md 1단계 운영 결정 2, 계산 세부 2-1).

    python -m hte.run.forward_perf [--track B]   # 기록 → 주별 실현 성과·요약 (파일은 artifacts/forward_perf/{트랙}/)

주별 실현 성과 (기록 하나 = 신호일 s 하나). 평가기(hte.eval.metrics.EvalData)와 같은 계산이다.
- 진입 = 패널에서 s 다음 거래일 시가. 청산 = 다음 주 신호일(그 주 마지막 거래일)의 다음 거래일 시가.
  청산일에 거래가 없으면 직전 종가 (상장폐지면 마지막 종가). 청산일이 패널에 없으면 아직 미실현(pending).
- 매수 가능 = s의 유니버스 ∧ 진입일 거래 있음. 기록된 종목 중 매수 불가 종목은 빼고 나머지를 동일가중한다.
- 벤치마크 = 매수 가능한 유니버스 전체 동일가중.
- 회전율(편도) = 0.5·Σ|w − w_직전|. w_직전은 바로 앞 주 신호일의 기록이 valid이고 실현됐을 때만 쓰고,
  아니면 0 (현금에서 새로 산 것으로 본다. 평가기에서 건너뛴 리밸런싱 다음과 같다).
- 비용 = 회전율 × (매수·매도 슬리피지 + 수수료 + 진입일 기준 매도세) (config/costs.yaml).
- 순초과수익 = 포트폴리오 − 벤치마크 − 비용.

요약은 status = valid 기록만 쓴다. 판정은 유효 실현 104주(보류면 156주)에서만 낸다.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import ROOT
from ..eval.metrics import WEEKS, Costs, nw_t, weekly_signal_days

FORWARD_DIR = ROOT / "artifacts" / "forward"
OUT_DIR = ROOT / "artifacts" / "forward_perf"
NW_LAGS = 4
VERDICT_WEEKS = (104, 156)
T_CONFIRM = 1.65


def load_records(d: Path = FORWARD_DIR) -> list[dict]:
    recs = []
    for p in sorted(d.glob("????-??-??.json")):
        recs.append(json.loads(p.read_text(encoding="utf-8")))
    return sorted(recs, key=lambda r: r["signal_date"])


class Market:
    """평가기와 같은 가격 처리. 배열은 (T × N)."""

    def __init__(self, dates: pd.DatetimeIndex, tickers: pd.Index, open_: np.ndarray, close: np.ndarray,
                 has_trade: np.ndarray, universe: np.ndarray, costs: Costs):
        self.dates, self.tickers, self.costs = dates, tickers, costs
        self.open = np.asarray(open_, dtype=np.float64)
        self.close_ff = pd.DataFrame(np.asarray(close, dtype=np.float64)).ffill().to_numpy()
        self.traded = np.asarray(has_trade) & np.isfinite(self.open) & (self.open > 0)
        self.universe = np.asarray(universe, dtype=bool)
        self.sig_days = weekly_signal_days(dates)

    @classmethod
    def from_panels(cls, start="2024-01-01") -> "Market":
        from ..data.panels import Panels
        p = Panels.load()
        r = p.rows(start, p.dates[-1])
        return cls(p.dates[r], p.tickers, p["open"][r], p["close"][r], p.has_trade[r], p.universe[r], Costs.load())

    def holding(self, signal_date: pd.Timestamp):
        """(진입 행, 청산 행, 종목별 보유 수익률 또는 None(미실현))."""
        if signal_date not in self.dates:
            return None, None, None
        si = self.dates.get_loc(signal_date)
        k = np.searchsorted(self.sig_days, si)
        if k >= len(self.sig_days) or self.sig_days[k] != si or k + 1 >= len(self.sig_days):
            return si + 1 if si + 1 < len(self.dates) else None, None, None
        entry, exit_ = si + 1, self.sig_days[k + 1] + 1
        buy_ok = self.universe[si] & self.traded[entry]
        px_out = np.where(self.traded[exit_], self.open[exit_], self.close_ff[exit_ - 1])
        with np.errstate(invalid="ignore", divide="ignore"):
            ret = np.where(buy_ok, px_out / self.open[entry] - 1, np.nan)
        ret[~np.isfinite(ret)] = np.nan
        return entry, exit_, ret


def realize(records: list[dict], mkt: Market) -> pd.DataFrame:
    rows, prev = [], {}                  # prev: 신호일 → 실현된 valid 기록의 실효 비중 (종목 열 → 비중)
    for r in records:
        s = pd.Timestamp(r["signal_date"])
        row = {"signal_date": r["signal_date"], "status": r.get("status"), "realized": False}
        if r.get("status") not in ("valid", "late", "pre_forward") or not r.get("holdings"):
            rows.append(row)
            continue
        entry, exit_, ret = mkt.holding(s)
        if entry is not None:
            row["entry_date"] = str(mkt.dates[entry].date())
            row["entry_matches_record"] = row["entry_date"] == r.get("entry_date")
        if ret is None:
            rows.append(row)
            continue
        cols = mkt.tickers.get_indexer([h["ticker"] for h in r["holdings"]])
        if (cols < 0).any():
            raise RuntimeError(f"{r['signal_date']}: 패널에 없는 종목 {np.asarray(r['holdings'])[cols < 0][:3]}")
        held = cols[np.isfinite(ret[cols])]
        w = {int(c): 1.0 / len(held) for c in held} if len(held) else {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            bench = float(np.nanmean(ret))
        port = float(np.mean(ret[held])) if len(held) else 0.0
        k = np.searchsorted(mkt.sig_days, mkt.dates.get_loc(s))
        prev_date = str(mkt.dates[mkt.sig_days[k - 1]].date()) if k > 0 else None
        w_prev = prev.get(prev_date, {})
        turnover = 0.5 * sum(abs(w.get(c, 0.0) - w_prev.get(c, 0.0)) for c in set(w) | set(w_prev)) if w_prev \
            else sum(w.values())
        cost = turnover * float(mkt.costs.round_trip(pd.DatetimeIndex([mkt.dates[entry]]))[0])
        if r["status"] == "valid":
            prev[r["signal_date"]] = w
        row.update({"realized": True, "exit_date": str(mkt.dates[exit_].date()), "n_holdings": len(r["holdings"]),
                    "n_bought": int(len(held)), "port": port, "bench": bench, "turnover": float(turnover),
                    "cost": cost, "excess_gross": port - bench, "excess_net": port - bench - cost})
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> dict:
    v = df[(df.get("status") == "valid") & df.get("realized", False).astype(bool)] if len(df) else df
    out = {"records": int(len(df)), "by_status": df["status"].value_counts().to_dict() if len(df) else {},
           "valid_realized_weeks": int(len(v))}
    if len(v) == 0:
        return out
    x = v["excess_net"].to_numpy(dtype=float)
    sd = x.std(ddof=1) if len(x) > 1 else float("nan")
    out.update({"excess_net_annual": float(x.mean() * WEEKS),
                "ir_net": float(x.mean() / sd * np.sqrt(WEEKS)) if sd and sd > 0 else None,
                "ir_net_t": nw_t(x, NW_LAGS) if len(x) >= 10 else None,
                "cumulative_excess_net": float(np.prod(1 + x) - 1),
                "mean_turnover": float(v["turnover"].mean()), "mean_bought": float(v["n_bought"].mean())})
    out["verdict"] = verdict(len(x), out["ir_net_t"])
    return out


def verdict(n: int, t) -> str:
    """운영 결정 2: 104주에 t ≥ 1.65 확인, t ≤ 0 실패, 그 사이 보류 → 156주에 같은 기준, 그때도 사이면 확인 안 됨."""
    if n < VERDICT_WEEKS[0]:
        return f"판정 전 ({n}/{VERDICT_WEEKS[0]}주)" + (" — 52주 기술 보고 시점 지남" if n >= 52 else "")
    if t is None or not np.isfinite(t):
        return "판정 불가 (t 없음)"
    if t >= T_CONFIRM:
        return "확인"
    if t <= 0:
        return "실패"
    return "보류 (156주에 다시 판정)" if n < VERDICT_WEEKS[1] else "확인 안 됨"


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=["A", "B"], default="A")
    args = ap.parse_args()
    src = FORWARD_DIR if args.track == "A" else FORWARD_DIR / "B"
    out_dir = OUT_DIR / args.track
    recs = load_records(src)
    if not recs:
        print(f"트랙 {args.track}: 기록이 없다")
        return
    first = min(r["signal_date"] for r in recs)
    mkt = Market.from_panels(start=str((pd.Timestamp(first) - pd.Timedelta(days=21)).date()))
    df = realize(recs, mkt)
    summ = summarize(df)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "weekly.csv", index=False, encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    cols = [c for c in ("signal_date", "status", "realized", "entry_date", "exit_date", "n_bought", "turnover",
                        "excess_net") if c in df]
    print(df[cols].to_string(index=False))
    print(json.dumps(summ, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
