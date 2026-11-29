"""A 보충: 학습<검증 비대칭이 어디서 오는가 — 대조군·초기화(피드백 전)·진화 후."""
import glob
import numpy as np
import pandas as pd
from common import ART, METHODS, run_ids, templates

ctl = pd.concat([pd.read_parquet(f) for f in glob.glob(str(ART / "control" / "control_v2_s*.parquet"))])
def desc(df, name):
    df = df[df.ir_net_train.notna() & df.ir_net_valid.notna()]
    top = df[df.score >= df.score.quantile(0.9)]
    print(f"{name:28} n={len(df):4}  IR_tr 중앙 {df.ir_net_train.median():+.2f} IR_va {df.ir_net_valid.median():+.2f} "
          f"corr(tr,va) {np.corrcoef(df.ir_net_train, df.ir_net_valid)[0,1]:+.2f} | 상위10% IR_tr {top.ir_net_train.median():+.2f} "
          f"IR_va {top.ir_net_valid.median():+.2f}, va>tr {np.mean(top.ir_net_valid > top.ir_net_train):.2f}")
desc(ctl, "control (무작위 템플릿)")
for m in ["B_d", "C_d", "E_d", "G1_d", "H2_d"]:
    ts = [templates(r) for r in run_ids(m)]
    ts = pd.concat([t for t in ts if t is not None])
    if "op" in ts:
        desc(ts[ts.op == "init"], f"{m} init (피드백 전 제안)")
        desc(ts[ts.op != "init"], f"{m} evolved")
    else:
        desc(ts, f"{m} all")
