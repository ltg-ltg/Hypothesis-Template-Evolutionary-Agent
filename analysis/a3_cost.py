"""A 보충: 비용 잠식. 시행 로그의 학습 구간 IR 비용 전·후와 회전율."""
import numpy as np
import pandas as pd
from common import all_trials, trials

def unpack(t):
    tr = pd.json_normalize(t["train"]).add_prefix("tr_")
    va = pd.json_normalize(t["valid"]).add_prefix("va_")
    return pd.concat([t[["method", "run_id", "score"]].reset_index(drop=True), tr, va], axis=1)

t = unpack(all_trials(["R", "B_d", "E_d", "G1_d", "H2_d"]))
c = trials("control_v2_s10"); c["method"], c["run_id"] = "control", "c"
for s in ("s11", "s12", "s13"):
    x = trials(f"control_v2_{s}"); x["method"], x["run_id"] = "control", s; c = pd.concat([c, x])
t = pd.concat([unpack(c.reset_index(drop=True)), t], ignore_index=True)
t["drag"] = t.tr_ir_gross - t.tr_ir_net
for m, g in t.groupby("method"):
    print(f"{m:8} n={len(g):5} 학습 IR 비용전 중앙 {g.tr_ir_gross.median():+.2f} 비용후 {g.tr_ir_net.median():+.2f} "
          f"잠식 {g.drag.median():.2f} | 회전율 중앙 {g.tr_turnover.median():.2f} | 비용전 IR≥0.6 비율 {np.mean(g.tr_ir_gross>=0.6):.3f}, 비용후 {np.mean(g.tr_ir_net>=0.6):.3f}")
b = pd.cut(t.tr_turnover, [0, .1, .2, .3, .5, .8, 2])
print(t.groupby(b, observed=True).agg(n=("drag", "size"), drag=("drag", "median"), gross=("tr_ir_gross", "median"),
                                      net=("tr_ir_net", "median"), p_net06=("tr_ir_net", lambda x: np.mean(x >= .6))).round(3).to_string())
