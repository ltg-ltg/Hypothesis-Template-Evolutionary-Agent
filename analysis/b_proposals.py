"""B. 제안 품질: 채우기 단위 '실제 관문' 통과율 (IR_comb ≥ 0.6, 비용 후)과 학습 곡선."""
import numpy as np
import pandas as pd
from common import METHODS, all_trials, trials

def unpack(t):
    tr = pd.json_normalize(t["train"]).add_prefix("tr_")
    va = pd.json_normalize(t["valid"]).add_prefix("va_")
    keep = [c for c in ["method", "run_id", "trial", "score", "op", "round", "template", "hypothesis", "fill_kind"] if c in t]
    return pd.concat([t[keep].reset_index(drop=True), tr, va], axis=1)

t = unpack(all_trials([m for m in METHODS if m != "H3_d"]))
t["ir_comb"] = (6 * t.tr_ir_net + 2 * t.va_ir_net) / 8
t["gate"] = t.ir_comb >= 0.6
t["gate_gross"] = (6 * t.tr_ir_gross + 2 * t.va_ir_gross) / 8 >= 0.6
t["phase"] = pd.cut(t.trial, [-1, 49, 99, 149, 199], labels=["0-49", "50-99", "100-149", "150-199"])

print("B1 방식별 채우기 단위 관문 통과율 (IR_comb 비용후 ≥ 0.6) / 비용전 / IR_comb 중앙값")
g = t.groupby("method").agg(n=("gate", "size"), gate=("gate", "mean"), gate_gross=("gate_gross", "mean"),
                            ir_comb_med=("ir_comb", "median"), ir_comb_p90=("ir_comb", lambda x: x.quantile(.9)))
print(g.reindex([m for m in METHODS if m in g.index]).round(3).to_string())

print("\nB2 학습 곡선: 시행 구간별 관문 통과율")
lc = t.pivot_table(index="method", columns="phase", values="gate", aggfunc="mean", observed=False)
print(lc.reindex([m for m in METHODS if m in lc.index]).round(3).to_string())

print("\nB3 연산자별 (D 이후)")
d = t[t.op.notna()]
print(d.groupby("op").agg(n=("gate", "size"), gate=("gate", "mean"), ir_comb_med=("ir_comb", "median")).round(3).to_string())

print("\nB4 카테고리별 (가설 방식 전체, 채우기 단위)")
h = t[t.hypothesis.notna()].copy()
h["category"] = h.hypothesis.map(lambda x: x.get("category") if isinstance(x, dict) else None)
h["direction"] = h.hypothesis.map(lambda x: x.get("direction") if isinstance(x, dict) else None)
print(h.groupby("category").agg(n=("gate", "size"), gate=("gate", "mean"), ir_comb_med=("ir_comb", "median"),
                                 ir_gross_tr_med=("tr_ir_gross", "median")).sort_values("gate", ascending=False).round(3).to_string())
print("\nB5 방향별", h.groupby("direction").gate.agg(["size", "mean"]).round(3).to_dict())
