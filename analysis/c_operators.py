"""C. 진화 연산자 효과: 자식 − 부모 (템플릿 단위, 채우기 중앙값). 실제 관문 지표 IR_comb와 점수 둘 다."""
import json
import numpy as np
import pandas as pd
from common import run_ids, templates

rows = []
for m in ["D_d", "E_d", "G1_d", "G2_d", "G3_d", "H1_d", "H2_d"]:
    for rid in run_ids(m):
        t = templates(rid)
        t["ir_comb"] = (6 * t.ir_net_train + 2 * t.ir_net_valid) / 8
        t["gap"] = (t.ir_net_train - t.ir_net_valid).abs()
        byid = t.set_index("id")
        for _, c in t[t.op != "init"].iterrows():
            par = list(c.parents) if c.parents is not None else []
            if not par:
                continue
            ps = byid.loc[[p for p in par if p in byid.index]]
            best = ps.loc[ps.score.idxmax()] if ps.score.notna().any() else ps.iloc[0]
            rows.append({"method": m, "run": rid, "op": c.op, "failure_parent": best.failure,
                         "d_score": c.score - best.score, "d_comb": c.ir_comb - best.ir_comb,
                         "p_score": best.score, "p_comb": best.ir_comb, "c_comb": c.ir_comb, "c_score": c.score,
                         "d_turn": c.turnover_valid - best.turnover_valid, "d_gap": c.gap - best.gap,
                         "c_ic_tr": c.ic_train, "p_ic_tr": best.ic_train, "d_spread": c.score_spread - best.score_spread})
d = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)
print("자식 수", len(d))
print("\nC1 연산자별 자식−부모 (중앙값) 과 개선 비율")
print(d.groupby("op").agg(n=("d_comb", "size"), d_score=("d_score", "median"), d_comb=("d_comb", "median"),
                          better_comb=("d_comb", lambda x: np.mean(x > 0)),
                          child_gate=("c_comb", lambda x: np.mean(x >= 0.6))).round(3).to_string())

print("\nC2 부모 수준별 (평균 회귀 확인): 부모 IR_comb 구간 → 자식 IR_comb 중앙값, 개선 비율")
b = pd.cut(d.p_comb, [-9, -0.5, 0, 0.3, 0.6, 9])
print(d.groupby(b, observed=True).agg(n=("d_comb", "size"), p=("p_comb", "median"), c=("c_comb", "median"),
                                      better=("d_comb", lambda x: np.mean(x > 0))).round(3).to_string())
slope = np.polyfit(d.dropna(subset=["p_comb", "c_comb"]).p_comb, d.dropna(subset=["p_comb", "c_comb"]).c_comb, 1)
print(f"   자식 = {slope[0]:.2f}·부모 + {slope[1]:.2f}  (유전율 근사)")

print("\nC3 부모 실패 유형별: 진단이 가리킨 문제가 자식에서 고쳐졌는가 (D 이후 진단 기준)")
fx = {"high_turnover": ("d_turn", lambda x: np.mean(x < 0)), "overfit": ("d_gap", lambda x: np.mean(x < 0)),
      "sign_mismatch": ("c_ic_tr", lambda x: np.mean(x > 0)), "slot_unstable": ("d_spread", lambda x: np.mean(x < 0))}
for f, g in d.groupby("failure_parent"):
    extra = ""
    if f in fx:
        col, fn = fx[f]
        extra = f", 해당 문제 개선 비율 {fn(g[col].dropna()):.2f}"
    print(f"   {f:14} n={len(g):3} IR_comb 개선 비율 {np.mean(g.d_comb > 0):.2f}, 자식 관문 통과 {np.mean(g.c_comb >= 0.6):.3f}{extra}")

print("\nC4 방식별")
print(d.groupby("method").agg(n=("d_comb", "size"), d_comb=("d_comb", "median"), better=("d_comb", lambda x: np.mean(x > 0)),
                              child_gate=("c_comb", lambda x: np.mean(x >= 0.6))).round(3).to_string())
print("\nC5 관문 통과 템플릿(IR_comb≥0.6)을 부모로 둔 자식:", end=" ")
gp = d[d.p_comb >= 0.6]
print(f"n={len(gp)}, 자식도 통과 {np.mean(gp.c_comb >= 0.6):.2f}, 부모보다 개선 {np.mean(gp.d_comb > 0):.2f}")
