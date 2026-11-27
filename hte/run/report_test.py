"""테스트 보고 (docs/comparison_protocol.md 4절). **한 번만** 실행한다.

    python -m hte.run.report_test --reason "1차 비교: A, R, B_q, B_d" [--confirm]

동결된 선택 파일(artifacts/selections/*.json)을 모두 읽어, 최종 후보 목록을 open_test()에 기록한 뒤
테스트 구간을 포함한 평가 범위로 채택 신호를 다시 계산한다. --confirm 없이 실행하면 무엇을 열지만 보여 준다.

출력: artifacts/reports/test_report_p{version}.json, .md
"""
from __future__ import annotations

import argparse
import itertools
import json

import numpy as np
import pandas as pd

from ..config import ROOT, load_yaml
from ..data.panels import Panels
from ..eval.metrics import EvalData, signal_corr
from ..eval.periods import TEST_LOG, open_test
from ..eval.selection import adopted_signal
from ..expr.evaluate import Evaluator
from ..expr.grammar import Grammar
from ..expr.ops import Ops

SEL_DIR = ROOT / "artifacts" / "selections"
REPORT_DIR = ROOT / "artifacts" / "reports"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reason", required=True)
    ap.add_argument("--confirm", action="store_true")
    args = ap.parse_args()
    protocol = load_yaml("protocol.yaml")
    sels = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(SEL_DIR.glob("*.json"))]
    sels = [s for s in sels if s["protocol_version"] == protocol["version"]]
    chosen = [(s, c) for s in sels for c in s["candidates"] if c["status"] == "selected"]
    ids = sorted({c["candidate_id"] for _, c in chosen})
    print(f"선택 파일 {len(sels)}개, 최종 후보 {len(chosen)}개 (고유 {len(ids)}개)")
    for s in sels:
        print(f"  {s['run_id']:20} {s['method']:5} 선택 {s['n_selected']}")
    if TEST_LOG.exists():
        print(f"주의: 테스트가 이미 열린 기록이 있다 ({TEST_LOG})")
    if not args.confirm:
        print("--confirm을 주면 테스트를 연다. 연 뒤에는 이 선택을 바꿀 수 없다.")
        return

    open_test(args.reason, ids)
    g, panels = Grammar(), Panels.load()
    data = EvalData.build(panels, include_test=True)
    ev = Evaluator.from_panels(g, panels, rows=data.rows)
    ops = Ops(g.numeric["min_periods_ratio"], g.numeric["min_cs_count"])
    per_cand, ranks = [], {}
    for s, c in chosen:
        sig = adopted_signal(c["adopted_exprs"], g, ev, ops)
        if c.get("sign", 1) == -1:
            sig = -sig
        m = data.metrics(sig, "test")
        ranks[(s["run_id"], c["candidate_id"])] = data.signal_at_rebalances(sig, "test")
        per_cand.append({"run_id": s["run_id"], "method": s["method"], "candidate_id": c["candidate_id"],
                         "template": c["template"], "adopted_exprs": c["adopted_exprs"], "score": c["score"],
                         **{f"test_{k}": m.get(k) for k in ("ir_net", "ir_gross", "ic_mean", "excess_net",
                                                            "turnover", "ir_net_t", "n_reb")}})
    df = pd.DataFrame(per_cand)
    runs = []
    for s in sels:
        d = df[df["run_id"] == s["run_id"]] if len(df) else df
        keys = [k for k in ranks if k[0] == s["run_id"]]
        pc = [abs(signal_corr(ranks[a], ranks[b])) for a, b in itertools.combinations(keys, 2)]
        summ_path = ROOT / "artifacts" / "runs" / s["run_id"] / "summary.json"
        summ = json.loads(summ_path.read_text(encoding="utf-8")) if summ_path.exists() else {}
        runs.append({"run_id": s["run_id"], "method": s["method"], "n_selected": s["n_selected"],
                     "mean_test_ir_net": float(d["test_ir_net"].mean()) if len(d) else None,
                     "frac_test_positive": float((d["test_ir_net"] > 0).mean()) if len(d) else None,
                     "mean_test_ic": float(d["test_ic_mean"].mean()) if len(d) else None,
                     "mean_pairwise_corr": float(np.mean(pc)) if pc else None,
                     "llm_cost_usd": (summ.get("llm") or {}).get("cost"), "wall_seconds": summ.get("seconds_total")})
    rdf = pd.DataFrame(runs)
    by_method = rdf.groupby("method").agg(
        runs=("run_id", "count"), runs_with_selection=("n_selected", lambda x: int((x > 0).sum())),
        mean_test_ir_net=("mean_test_ir_net", "mean"), sd_test_ir_net=("mean_test_ir_net", "std"),
        mean_n_selected=("n_selected", "mean"), frac_test_positive=("frac_test_positive", "mean"),
        llm_cost_usd=("llm_cost_usd", "sum")).reset_index()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out = {"protocol_version": protocol["version"], "reason": args.reason, "by_method": by_method.to_dict("records"),
           "runs": runs, "candidates": per_cand}
    base = REPORT_DIR / f"test_report_p{protocol['version']}"
    base.with_suffix(".json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    base.with_suffix(".md").write_text("# 테스트 보고\n\n```\n" + by_method.round(3).to_string(index=False) +
                                       "\n```\n\n```\n" + rdf.round(3).to_string(index=False) + "\n```\n",
                                       encoding="utf-8")
    print(by_method.round(3).to_string())


if __name__ == "__main__":
    main()
