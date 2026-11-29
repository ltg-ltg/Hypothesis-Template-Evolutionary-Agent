"""새로움 관문 (프로토콜 v2): 알려진 팩터 라이브러리(config/novelty.yaml)를 뺀 잔차 신호의 성과.

잔차는 리밸런싱 신호일에만 계산한다 (평가는 그날의 신호만 쓴다). 그 외 날짜는 NaN.
"""
from __future__ import annotations

import numpy as np

from ..config import load_yaml
from ..expr.evaluate import Evaluator
from ..expr.grammar import Grammar
from ..expr.ops import Ops
from .metrics import EvalData, nw_t

SEGMENTS = ("train", "valid")


class FactorLibrary:
    def __init__(self, g: Grammar, ev: Evaluator, data: EvalData, cfg: dict | None = None):
        self.cfg = cfg or load_yaml("novelty.yaml")
        self.g, self.ev, self.data = g, ev, data
        self.ops = Ops(g.numeric["min_periods_ratio"], g.numeric["min_cs_count"])
        self.names = list(self.cfg["library"])
        self.rows = np.unique(np.concatenate([data.schedules[s].sig for s in SEGMENTS]))
        ranks = [self.ops.rank(ev.evaluate(g.parse(e)).astype(np.float64))[self.rows] for e in self.cfg["library"].values()]
        self.X = np.stack(ranks, -1)                                    # (리밸런싱일, 종목, 팩터)

    def residual(self, signal: np.ndarray) -> np.ndarray:
        rc = self.cfg["residual"]
        y = self.ops.rank(signal.astype(np.float64))[self.rows]
        X = np.where(np.isfinite(self.X), self.X, rc["fill_missing_rank"])
        res = np.full(signal.shape, np.nan, dtype=np.float64)
        for i, r in enumerate(self.rows):
            ok = np.isfinite(y[i])
            if ok.sum() < rc["min_names"]:
                continue
            A = np.c_[np.ones(ok.sum()), X[i][ok]]
            beta, *_ = np.linalg.lstsq(A, y[i][ok], rcond=None)
            res[r, ok] = y[i][ok] - A @ beta
        return res.astype(np.float32)

    def evaluate(self, signal: np.ndarray) -> dict:
        """잔차 신호의 학습·검증 IR(비용 전·후)과 학습+검증 NW t (gate.series 기준)."""
        res = self.residual(signal)
        out, series = {}, []
        for seg in SEGMENTS:
            m, s = self.data.metrics(res, seg, return_series=True)
            out[f"ir_net_{seg}"] = m.get("ir_net")
            out[f"turnover_{seg}"] = m.get("turnover")
            out[f"ir_gross_{seg}"] = m.get("ir_gross")
            if s is not None:
                series.append(s[self.cfg["gate"]["series"]].to_numpy())
        out["t"] = nw_t(np.concatenate(series), self.data.cfg["nw_lags"]) if series else float("nan")
        return out
