"""신호 평가: 주간 리밸런싱 일정, 선행 수익률, 지표.

    data = EvalData.build(panels)                 # 탐색 모드: 계산 범위 = [warmup_start, 검증 끝]
    ev = Evaluator.from_panels(grammar, panels, rows=data.rows)
    sig = ev.evaluate(node)
    m = data.metrics(sig, "train")                # dict
    m, series = data.metrics(sig, "valid", return_series=True)

시간 순서 (리밸런싱 하나)
    신호일 s: 그 주의 마지막 거래일. s 종가까지의 정보로 만든 신호.
    진입일 s+1 시가. 신호일 유니버스에 있고 진입일에 거래가 있어야 매수할 수 있다.
    청산: 다음 리밸런싱의 진입일 시가. 그날 거래가 없으면 직전 종가 (상장폐지면 마지막 종가, 정리매매 포함).
    청산일이 구간 끝을 넘는 리밸런싱은 쓰지 않는다.

지표 (구간별)
    ic_*            신호와 보유 수익률의 횡단면 순위 상관 (RankIC)
    excess_*, ir_*  상위 분위 동일가중 − 유니버스 동일가중. net은 회전율 × 거래비용 차감
    turnover        리밸런싱당 편도 회전율
    *_t             Newey-West t값 (주간 계열의 자기상관 고려)
    yearly_*        연도별 값 (안정성 진단)
"""
from __future__ import annotations

from dataclasses import dataclass

import bottleneck as bn
import numpy as np
import pandas as pd
import yaml

from ..config import CONFIG_DIR, load_yaml
from .periods import SEARCH_SEGMENTS, Periods

WEEKS = 52


@dataclass
class Costs:
    sell_tax: list[tuple[pd.Timestamp, float]]
    commission: float
    slippage: float

    @classmethod
    def load(cls) -> "Costs":
        raw = yaml.safe_load((CONFIG_DIR / "costs.yaml").read_text(encoding="utf-8"))
        tax = sorted((pd.Timestamp(r["from"]), float(r["rate"])) for r in raw["sell_tax"])
        return cls(tax, float(raw["commission"]), float(raw["slippage"]))

    def tax_at(self, days: pd.DatetimeIndex) -> np.ndarray:
        starts = pd.DatetimeIndex([s for s, _ in self.sell_tax])
        rates = np.array([r for _, r in self.sell_tax])
        pos = starts.searchsorted(days, side="right") - 1
        return np.where(pos >= 0, rates[np.clip(pos, 0, None)], 0.0)

    def round_trip(self, days: pd.DatetimeIndex) -> np.ndarray:
        """편도 회전율 1당 비용: 매수(슬리피지+수수료) + 매도(슬리피지+수수료+세금)."""
        return 2 * self.slippage + 2 * self.commission + self.tax_at(days)


def weekly_signal_days(dates: pd.DatetimeIndex) -> np.ndarray:
    """주의 마지막 거래일 위치. 다음 거래일이 없는 마지막 날은 뺀다."""
    iso = dates.isocalendar()
    key = iso["year"].to_numpy().astype(np.int64) * 100 + iso["week"].to_numpy().astype(np.int64)
    last = np.flatnonzero(np.append(key[1:] != key[:-1], True))
    return last[last < len(dates) - 1]


@dataclass
class Schedule:
    segment: str
    sig: np.ndarray            # 신호일 행 (계산 범위 기준)
    entry: np.ndarray
    exit: np.ndarray
    days: pd.DatetimeIndex     # 진입일
    ret: np.ndarray            # (리밸런싱 × 종목) 보유 수익률. 매수 불가면 NaN
    bench: np.ndarray          # 유니버스 동일가중 수익률
    cost_rate: np.ndarray      # 편도 회전율 1당 비용


def nw_t(x: np.ndarray, lags: int) -> float:
    """평균의 Newey-West t값."""
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return float("nan")
    e = x - x.mean()
    var = e @ e / n
    for k in range(1, min(lags, n - 1) + 1):
        var += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(var / n)) if var > 0 else float("nan")


def _row_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ok = np.isfinite(a) & np.isfinite(b)
    n = ok.sum(1)
    a, b = np.where(ok, a, 0.0), np.where(ok, b, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        da = np.where(ok, a - a.sum(1, keepdims=True) / n[:, None], 0.0)
        db = np.where(ok, b - b.sum(1, keepdims=True) / n[:, None], 0.0)
        return (da * db).sum(1) / np.sqrt((da ** 2).sum(1) * (db ** 2).sum(1))


def _rank_rows(x: np.ndarray) -> np.ndarray:
    return bn.nanrankdata(x, axis=1)


class EvalData:
    def __init__(self, dates: pd.DatetimeIndex, open_: np.ndarray, close: np.ndarray, has_trade: np.ndarray,
                 universe: np.ndarray, periods: Periods, costs: Costs, cfg: dict, segments=SEARCH_SEGMENTS,
                 rows: slice = slice(None)):
        self.dates, self.periods, self.costs, self.cfg, self.rows = dates, periods, costs, cfg, rows
        self.shape = open_.shape
        close_ff = pd.DataFrame(close).ffill().to_numpy()
        traded = has_trade & np.isfinite(open_) & (open_ > 0)
        all_sig = weekly_signal_days(dates)
        self.schedules: dict[str, Schedule] = {}
        for seg in segments:
            start, _ = periods.segments[seg]
            end = periods.end_of(seg, dates[-1])
            lo, hi = dates.searchsorted(start), dates.searchsorted(end, side="right") - 1
            if seg != "train":
                lo += periods.gap_days
            sig = all_sig[(all_sig >= lo) & (all_sig <= hi)]
            nxt = np.searchsorted(all_sig, sig, side="right")
            ok = nxt < len(all_sig)
            sig, exit_ = sig[ok], all_sig[nxt[ok]] + 1
            keep = exit_ <= hi
            sig, exit_ = sig[keep], exit_[keep]
            entry = sig + 1
            buy_ok = universe[sig] & traded[entry]
            px_in = open_[entry]
            px_out = np.where(traded[exit_], open_[exit_], close_ff[exit_ - 1])
            with np.errstate(invalid="ignore", divide="ignore"):
                ret = np.where(buy_ok, px_out / px_in - 1, np.nan)
            ret[~np.isfinite(ret)] = np.nan
            bench = bn.nanmean(ret, axis=1)
            days = dates[entry]
            self.schedules[seg] = Schedule(seg, sig, entry, exit_, days, ret, bench, costs.round_trip(days))

    @classmethod
    def build(cls, panels, include_test: bool = False, periods: Periods | None = None,
              costs: Costs | None = None, cfg: dict | None = None) -> "EvalData":
        """탐색 모드: [warmup_start, 검증 끝]. include_test=True는 periods.open_test를 먼저 호출한 뒤에만."""
        periods = periods or Periods.load()
        end = periods.end_of("test", panels.dates[-1]) if include_test else periods.search_end
        rows = panels.rows(periods.warmup_start, end)
        segs = SEARCH_SEGMENTS + (("test",) if include_test else ())
        return cls(panels.dates[rows], np.asarray(panels["open"][rows], dtype=np.float64),
                   np.asarray(panels["close"][rows], dtype=np.float64), np.asarray(panels.has_trade[rows]),
                   np.asarray(panels.universe[rows]), periods, costs or Costs.load(), cfg or load_yaml("eval.yaml"),
                   segs, rows)

    # ------------------------------------------------------------ 지표
    def metrics(self, signal: np.ndarray, segment: str, return_series: bool = False):
        if signal.shape != self.shape:
            raise ValueError(f"신호 모양 {signal.shape} ≠ 평가 범위 {self.shape}")
        sc = self.schedules[segment]
        q, min_names = self.cfg["quantile"], self.cfg["min_names"]
        s = signal[sc.sig].astype(np.float64)
        s = np.where(np.isfinite(sc.ret), s, np.nan)
        valid = np.isfinite(s)
        n_valid = valid.sum(1)
        n_tradable = np.isfinite(sc.ret).sum(1)
        rows_ok = n_valid >= min_names
        coverage = float(np.mean(n_valid / np.maximum(n_tradable, 1)))
        out = {"segment": segment, "n_reb": int(rows_ok.sum()), "coverage": coverage}
        if rows_ok.sum() < 10:
            return (out, None) if return_series else out

        r_s = _rank_rows(s)
        pct = r_s / n_valid[:, None]
        ic = _row_corr(r_s, _rank_rows(np.where(valid, sc.ret, np.nan)))
        top = valid & (pct > 1 - q)
        bot = valid & (pct <= q)
        n_top = np.maximum(top.sum(1), 1)
        ret0 = np.nan_to_num(sc.ret)
        port = (ret0 * top).sum(1) / n_top
        low = (ret0 * bot).sum(1) / np.maximum(bot.sum(1), 1)
        w = top / n_top[:, None]
        w[~rows_ok] = 0.0
        turnover = np.r_[w[0].sum(), 0.5 * np.abs(np.diff(w, axis=0)).sum(1)]
        cost = turnover * sc.cost_rate
        ex_g = (port - sc.bench)
        ex_n = ex_g - cost
        ic, ex_g, ex_n, spread = ic[rows_ok], ex_g[rows_ok], ex_n[rows_ok], (port - low)[rows_ok]
        days = sc.days[rows_ok]
        lags = self.cfg["nw_lags"]

        def ir(x):
            sd = x.std(ddof=1)
            return float(x.mean() / sd * np.sqrt(WEEKS)) if sd > 0 else float("nan")

        years = days.year
        yearly_ic = pd.Series(ic).groupby(years).mean()
        yearly_ex = pd.Series(ex_n).groupby(years).sum()
        out.update({
            "ic_mean": float(np.nanmean(ic)), "ic_ir": ir(ic), "ic_t": nw_t(ic, lags),
            "excess_gross": float(ex_g.mean() * WEEKS), "excess_net": float(ex_n.mean() * WEEKS),
            "ir_gross": ir(ex_g), "ir_net": ir(ex_n), "ir_net_t": nw_t(ex_n, lags),
            "spread": float(spread.mean() * WEEKS),
            "turnover": float(turnover[rows_ok][1:].mean()) if rows_ok.sum() > 1 else float("nan"),
            "cost": float(cost[rows_ok].mean() * WEEKS),
            "pos_year_ic": float((yearly_ic > 0).mean()), "pos_year_excess": float((yearly_ex > 0).mean()),
            "yearly_ic": {int(k): float(v) for k, v in yearly_ic.items()},
            "yearly_excess": {int(k): float(v) for k, v in yearly_ex.items()},
        })
        if not return_series:
            return out
        series = pd.DataFrame({"ic": ic, "excess_gross": ex_g, "excess_net": ex_n}, index=days)
        return out, series

    def signal_at_rebalances(self, signal: np.ndarray, segment: str) -> np.ndarray:
        """풀 상관 계산용: 리밸런싱 신호일의 횡단면 순위 (float32)."""
        sc = self.schedules[segment]
        s = np.where(np.isfinite(sc.ret), signal[sc.sig].astype(np.float64), np.nan)
        return (_rank_rows(s) / np.isfinite(s).sum(1, keepdims=True)).astype(np.float32)


def signal_corr(a: np.ndarray, b: np.ndarray) -> float:
    """두 신호의 리밸런싱별 순위 상관 평균 (signal_at_rebalances 결과끼리)."""
    return float(np.nanmean(_row_corr(a.astype(np.float64), b.astype(np.float64))))


def score(m_train: dict, m_valid: dict, cfg: dict) -> float:
    """잠정 점수 (eval.yaml score). 지표가 없으면 NaN."""
    sc = cfg["score"]
    a, b = m_train.get(sc["metric"], np.nan), m_valid.get(sc["metric"], np.nan)
    if not (np.isfinite(a) and np.isfinite(b)):
        return float("nan")
    return float(sc["w_train"] * a + sc["w_valid"] * b - sc["gap_penalty"] * abs(a - b))
