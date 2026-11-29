"""테스트 보고 (docs/comparison_protocol.md 4절). **한 번만** 실행한다.

    python -m hte.run.report_test --reason "..." [--sets v1 v2] [--confirm]

동결된 선택 파일(v1: artifacts/selections/, v2: artifacts/selections_v2/)을 모두 읽어, 최종 후보 목록을 open_test()에 기록한 뒤
테스트 구간을 포함한 평가 범위로 채택 신호를 다시 계산한다. --confirm 없이 실행하면 무엇을 열지만 보여 준다.

출력: artifacts/reports/test_report_final.json, .md (사전 등록 비교: docs/test_plan.md)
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

SEL_DIRS = {"v1": ROOT / "artifacts" / "selections", "v2": ROOT / "artifacts" / "selections_v2"}
REPORT_DIR = ROOT / "artifacts" / "reports"


def load_sets(names):
    """선택 묶음: v1 = protocol.yaml(v1) 규칙 선택, v2 = v2 규칙 선택 (v1 실행 재채점 + v2 실행). 2026-11-29: 두 묶음을 한 번에 연다."""
    out = {}
    for name in names:
        ver = 1 if name == "v1" else 2
        sels = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(SEL_DIRS[name].glob("*.json"))]
        out[name] = [s for s in sels if s["protocol_version"] == ver]
    return out


def _mkey(s):
    """방식 이름 = 실행 ID의 프로토콜 앞부분 (B_d_p1_s0 → B_d, V2B_q_p2_s10 → V2B_q). 선택 파일의 method는 모델을 구분하지 않는다."""
    return s["run_id"].rsplit("_p", 1)[0]


def _welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return None
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return {"diff": float(a.mean() - b.mean()), "t": float((a.mean() - b.mean()) / se) if se > 0 else None,
            "n": [int(len(a)), int(len(b))]}


def _paired(rdf, m1, m0):
    x = rdf[rdf.method == m1].assign(seed=lambda d: d.run_id.str.rsplit("_s", n=1).str[1]).set_index("seed")
    y = rdf[rdf.method == m0].assign(seed=lambda d: d.run_id.str.rsplit("_s", n=1).str[1]).set_index("seed")
    d = (x["mean_test_ir_net"] - y["mean_test_ir_net"]).dropna()
    if len(d) < 2:
        return None
    sd = d.std(ddof=1)
    return {"diff": float(d.mean()), "t": float(d.mean() / (sd / np.sqrt(len(d)))) if sd > 0 else None, "n": int(len(d))}


PLANNED = [   # docs/test_plan.md 2절 (테스트를 열기 전에 고정). 모두 v2 묶음, 실행별 평균 테스트 IR(비용 차감)
    ("P1 v2 코어: V2B_d - B_d", "welch", ["V2B_d"], ["B_d"]),
    ("P2a 가설 단계 (v2): V2H_d - V2B_d", "paired", "V2H_d", "V2B_d"),
    ("P2b 가설 단계 (v1): 가설 방식 전체 - B_d", "welch", ["C_d", "D_d", "E_d", "G1_d", "G2_d", "G3_d", "H1_d", "H2_d", "H3_d"],
     ["B_d"]),
    ("P3a LLM 가치: V2B_d - A", "welch", ["V2B_d"], ["A"]),
    ("P3b LLM 가치: V2B_d - R", "welch", ["V2B_d"], ["R"]),
    ("R1 Qwen 재현 (탐색): V2H_q - V2B_q", "paired", "V2H_q", "V2B_q"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reason", required=True)
    ap.add_argument("--sets", nargs="*", default=["v1", "v2"])
    ap.add_argument("--confirm", action="store_true")
    args = ap.parse_args()
    sets = load_sets(args.sets)
    chosen = {name: [(s, c) for s in sels for c in s["candidates"] if c["status"] == "selected"] for name, sels in sets.items()}
    ids = sorted({c["candidate_id"] for ch in chosen.values() for _, c in ch})
    for name, sels in sets.items():
        print(f"[{name}] 선택 파일 {len(sels)}개, 최종 후보 {len(chosen[name])}개")
        for s in sels:
            print(f"  {s['run_id']:20} {_mkey(s):6} 선택 {s['n_selected']}")
    print(f"고유 후보 {len(ids)}개")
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
    cache = {}

    def test_of(c):
        key = (c["candidate_id"], c.get("sign", 1), tuple(c["adopted_exprs"]))
        if key not in cache:
            sig = adopted_signal(c["adopted_exprs"], g, ev, ops)
            if c.get("sign", 1) == -1:
                sig = -sig
            cache[key] = (data.metrics(sig, "test"), data.signal_at_rebalances(sig, "test"))
        return cache[key]

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    full = {"reason": args.reason, "sets": {}}
    md = ["# 테스트 보고 (한 번만 연다)", "", f"사유: {args.reason}", ""]
    for name, sels in sets.items():
        per_cand, ranks = [], {}
        for s, c in chosen[name]:
            m, rk = test_of(c)
            ranks[(s["run_id"], c["candidate_id"])] = rk
            per_cand.append({"run_id": s["run_id"], "method": _mkey(s), "candidate_id": c["candidate_id"],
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
            runs.append({"run_id": s["run_id"], "method": _mkey(s), "n_selected": s["n_selected"],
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
        planned = {}
        if name == "v2":
            for label, kind, a, b in PLANNED:
                if kind == "paired":
                    planned[label] = _paired(rdf, a, b)
                else:
                    planned[label] = _welch(rdf[rdf.method.isin(a)]["mean_test_ir_net"],
                                            rdf[rdf.method.isin(b)]["mean_test_ir_net"])
        full["sets"][name] = {"by_method": by_method.to_dict("records"), "runs": runs, "candidates": per_cand,
                              "planned": planned}
        md += [f"## 묶음 {name}", "", "```", by_method.round(3).to_string(index=False), "```", ""]
        if planned:
            md += ["사전 등록 비교 (docs/test_plan.md):", ""] + [f"- {k}: {v}" for k, v in planned.items()] + [""]
        md += ["```", rdf.round(3).to_string(index=False), "```", ""]
        print(f"[{name}]\n" + by_method.round(3).to_string())
        for k, v in planned.items():
            print(" ", k, v)
    base = REPORT_DIR / "test_report_final"
    base.with_suffix(".json").write_text(json.dumps(full, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    base.with_suffix(".md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
