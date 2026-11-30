"""테스트 확장 보고 (docs/test_extension.md). 새 시드 실행만 테스트로 평가한다. **한 번만** 실행한다.

    python -m hte.run.report_test_ext --reason "..." [--confirm | --rehearse]

새 실행의 선택 파일(selections_v2/·selections_v3/, 아래 NEW)을 읽어 새 후보만 open_test()에 둘째 기록으로 남긴 뒤 평가한다.
주 판정 = 새 시드만. 보조 = 첫 보고(artifacts/reports/test_report_final.json)의 실행별 값과 합친 것.
출력: artifacts/reports/test_report_ext.{json,md} (리허설: test_report_ext_rehearsal, 검증 구간)
"""
from __future__ import annotations

import argparse
import json
import warnings

import numpy as np
import pandas as pd

from ..config import ROOT
from ..data.panels import Panels
from ..eval.metrics import EvalData
from ..eval.periods import TEST_LOG, open_test
from ..eval.selection import adopted_signal
from ..expr.evaluate import Evaluator
from ..expr.grammar import Grammar
from ..expr.ops import Ops
from .report_test import REPORT_DIR, _mkey, _paired, _welch

S = ROOT / "artifacts"
NEW = ([("selections_v2", f"{m}_p1_s{s}") for m in ("A", "B_d") for s in range(10, 20)]
       + [("selections_v2", f"R_p1_s{s}") for s in range(110, 120)]
       + [("selections_v2", f"V2H_d_p2_s{s}") for s in range(15, 20)]
       + [("selections_v2", f"V2B_d_p2_s{s}") for s in range(20, 30)]
       + [("selections_v3", f"{m}_p3_s{s}") for m in ("V3BP_d", "V3BC_d") for s in range(20, 30)])

# (이름, 검정, a, b, 지표, a 시드, b 시드). 시드 None = 그 방식의 새 실행 전부. docs/test_extension.md 3절
CI, PL = "mean_test_ir_net", "pool_test_ir_net"
NEW_SEEDS = {"A": range(10, 20), "R": range(110, 120), "B_d": range(10, 20), "V2H_d": range(15, 20),
             "V2B_d": range(20, 30), "V3BP_d": range(20, 30), "V3BC_d": range(20, 30)}
PLANNED = [
    ("P1 V2B_d - B_d", "welch", "V2B_d", "B_d", CI), ("P1 [풀]", "welch", "V2B_d", "B_d", PL),
    ("P2a V2H_d - V2B_d (시드 15~19)", "paired", "V2H_d", "V2B_d", CI), ("P2a [풀]", "paired", "V2H_d", "V2B_d", PL),
    ("P3a V2B_d - A [풀]", "welch", "V2B_d", "A", PL), ("P3b V2B_d - R [풀]", "welch", "V2B_d", "R", PL),
    ("P4 V3BP_d - V2B_d [풀]", "paired", "V3BP_d", "V2B_d", PL), ("P4 후보 평균", "paired", "V3BP_d", "V2B_d", CI),
    ("X1 V3BC_d - V2B_d [풀]", "paired", "V3BC_d", "V2B_d", PL), ("X1 후보 평균", "paired", "V3BC_d", "V2B_d", CI),
]


def _seed(run_id):
    return int(run_id.rsplit("_s", 1)[1])


def compare(rdf, kind, a, b, col, new_only):
    """new_only: 각 방식의 새 시드만. P2a는 두 쪽 모두 시드 15~19 (V2B_d 15~19는 첫 보고에 열린 실행)."""
    x, y = rdf[rdf.method == a], rdf[rdf.method == b]
    if new_only:
        sa, sb = (range(15, 20), range(15, 20)) if a == "V2H_d" else (NEW_SEEDS[a], NEW_SEEDS[b])
        x, y = x[x.run_id.map(_seed).isin(sa)], y[y.run_id.map(_seed).isin(sb)]
    if kind == "paired":
        return _paired(pd.concat([x, y]), a, b, col)
    return _welch(x[col], y[col])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reason", required=True)
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--rehearse", action="store_true", help="테스트를 열지 않고 검증 구간으로 끝까지 돌린다")
    args = ap.parse_args()
    sels = [json.loads((S / d / f"{r}.json").read_text(encoding="utf-8")) for d, r in NEW]
    chosen = [(s, c) for s in sels for c in s["candidates"] if c["status"] == "selected"]
    ids = sorted({c["candidate_id"] for _, c in chosen})
    for s in sels:
        print(f"  {s['run_id']:20} {_mkey(s):7} 선택 {s['n_selected']}")
    print(f"새 실행 {len(sels)}개, 최종 후보 {len(chosen)}개, 고유 {len(ids)}개")
    if TEST_LOG.exists():
        print(f"테스트 열린 기록: {sum(1 for _ in TEST_LOG.open(encoding='utf-8'))}번")
    if not (args.confirm or args.rehearse):
        print("--confirm을 주면 테스트를 연다 (새 후보만). --rehearse는 검증 구간 리허설.")
        return

    SEG = "valid" if args.rehearse else "test"
    if not args.rehearse:
        open_test(args.reason, ids)
    g, panels = Grammar(), Panels.load()
    data = EvalData.build(panels, include_test=not args.rehearse)
    ev = Evaluator.from_panels(g, panels, rows=data.rows)
    ops = Ops(g.numeric["min_periods_ratio"], g.numeric["min_cs_count"])

    def sig_of(c):
        s = adopted_signal(c["adopted_exprs"], g, ev, ops).astype(np.float64)
        return -s if c.get("sign", 1) == -1 else s

    runs, per_cand = [], []
    for s in sels:
        cands = [c for c in s["candidates"] if c["status"] == "selected"]
        sigs = [sig_of(c) for c in cands]
        ms = [data.metrics(x.astype(np.float32), SEG) for x in sigs]
        for c, m in zip(cands, ms):
            per_cand.append({"run_id": s["run_id"], "method": _mkey(s), "candidate_id": c["candidate_id"],
                             "template": c["template"], **{f"test_{k}": m.get(k) for k in ("ir_net", "ic_mean", "turnover")}})
        if sigs:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                pool = np.nanmean(np.stack([ops.rank(x) for x in sigs]), axis=0).astype(np.float32)
            pool_ir = data.metrics(pool, SEG).get("ir_net")
        else:
            pool_ir = 0.0
        irs = [m.get("ir_net") for m in ms if m.get("ir_net") is not None]
        runs.append({"run_id": s["run_id"], "method": _mkey(s), "n_selected": s["n_selected"],
                     CI: float(np.mean(irs)) if irs else None, PL: pool_ir, "new": True})
        print(s["run_id"], runs[-1][CI], pool_ir, flush=True)
    new = pd.DataFrame(runs)
    old = pd.DataFrame([r for st in ("v2", "v3") for r in json.loads(
        (REPORT_DIR / "test_report_final.json").read_text(encoding="utf-8"))["sets"][st]["runs"]])
    old = old[old.method.isin(NEW_SEEDS)][["run_id", "method", "n_selected", CI, PL]].assign(new=False)
    old = old[~old.run_id.isin(new.run_id)]
    both = pd.concat([old, new], ignore_index=True)
    res = {"reason": args.reason, "segment": SEG, "runs": runs, "candidates": per_cand,
           "new_only": {k: compare(both, kind, a, b, col, True) for k, kind, a, b, col in PLANNED},
           "combined": {k: compare(both, kind, a, b, col, False) for k, kind, a, b, col in PLANNED}}
    by = both.groupby(["method", "new"])[[CI, PL, "n_selected"]].agg(["mean", "count"]).round(3)
    md = ["# 테스트 확장 보고", "", f"사유: {args.reason} (구간 {SEG})", "", "```", by.to_string(), "```", "",
          "## 주 판정 (새 시드만)", ""] + [f"- {k}: {v}" for k, v in res["new_only"].items()] + \
         ["", "## 보조 (기존 + 새 시드)", ""] + [f"- {k}: {v}" for k, v in res["combined"].items()]
    base = REPORT_DIR / ("test_report_ext_rehearsal" if args.rehearse else "test_report_ext")
    base.with_suffix(".json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    base.with_suffix(".md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
