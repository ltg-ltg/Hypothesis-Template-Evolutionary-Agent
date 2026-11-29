"""v3 주 지표: 실행의 최종 선택 후보들을 합친 풀 신호의 성과 (2026-11-29, docs/protocol_v3.md).

풀 신호 = 선택 후보마다 채택 신호(부호 적용)의 횡단면 순위를 동일가중 평균. 선택이 없으면 풀 t = 0.
학습+검증 주간 순초과수익(비용 차감) NW t와 구간별 IR.

    python -m hte.eval.pool_metric --runs V2B_d_p2_s10 ... [--sel-dir selections_v2]
"""
from __future__ import annotations

import argparse
import json
import warnings

import numpy as np

from ..config import ROOT
from ..data.panels import Panels
from ..expr.evaluate import Evaluator
from ..expr.grammar import Grammar
from ..expr.ops import Ops
from .metrics import EvalData, nw_t
from .selection import adopted_signal


class PoolScorer:
    def __init__(self, data: EvalData | None = None, segments=("train", "valid")):
        self.g, panels = Grammar(), Panels.load()
        self.data = data or EvalData.build(panels)
        self.ev = Evaluator.from_panels(self.g, panels, rows=self.data.rows)
        self.ops = Ops(self.g.numeric["min_periods_ratio"], self.g.numeric["min_cs_count"])
        self.segments = segments

    def signal(self, cands: list[dict]) -> np.ndarray | None:
        ranks = []
        for c in cands:
            s = adopted_signal(c["adopted_exprs"], self.g, self.ev, self.ops).astype(np.float64)
            if c.get("sign", 1) == -1:
                s = -s
            ranks.append(self.ops.rank(s))
        if not ranks:
            return None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(np.stack(ranks), axis=0).astype(np.float32)

    def score(self, cands: list[dict]) -> dict:
        sig = self.signal(cands)
        if sig is None:
            return {"n": 0, "pool_t": 0.0, **{f"pool_ir_net_{s}": None for s in self.segments}}
        out, ser = {"n": len(cands)}, []
        for seg in self.segments:
            m, s = self.data.metrics(sig, seg, return_series=True)
            out[f"pool_ir_net_{seg}"] = m.get("ir_net")
            if s is not None:
                ser.append(s["excess_net"].to_numpy())
        out["pool_t"] = float(nw_t(np.concatenate(ser), self.data.cfg["nw_lags"])) if ser else 0.0
        return out


def selected(sel: dict) -> list[dict]:
    return [c for c in sel["candidates"] if c.get("status") == "selected"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--sel-dir", default="selections_v2")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    ps = PoolScorer()
    res = {}
    for r in args.runs:
        sel = json.loads((ROOT / "artifacts" / args.sel_dir / f"{r}.json").read_text(encoding="utf-8"))
        res[r] = ps.score(selected(sel))
        print(r, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[r].items()}, flush=True)
    if args.out:
        (ROOT / args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
