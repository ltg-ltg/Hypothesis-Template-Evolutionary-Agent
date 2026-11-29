"""D. 가설의 기여: 방향 오류, 카테고리 예산 배분, 정합성 점수, B_d와의 차이."""
import json
import numpy as np
import pandas as pd
from common import all_trials, run_ids, templates

t = all_trials(["B_d", "C_d", "D_d", "E_d", "G1_d", "H2_d"])
irn = lambda s, k="ir_net": s.map(lambda d: d.get(k) if isinstance(d, dict) and d.get(k) is not None else np.nan)
t["ir_comb"] = (6 * irn(t.train) + 2 * irn(t.valid)) / 8
t["ic_tr"] = irn(t.train, "ic_mean")
t["gate"] = t.ir_comb >= 0.6
t["cat"] = t.hypothesis.map(lambda h: h.get("category") if isinstance(h, dict) else "(가설 없음)")

# D1 방향 오류: 방향 적용 후 학습 IC < 0
print("D1 방향 적용 후 학습 IC<0 비율 (채우기 단위)")
for m, g in t.groupby("method"):
    ops = g.op if "op" in g else pd.Series(["-"] * len(g))
    print(f"   {m:6} 전체 {np.mean(g.ic_tr < 0):.2f}" + (f" | init {np.mean(g[g.op == 'init'].ic_tr < 0):.2f}" if g.op.notna().any() else ""))

# D2 카테고리별 예산과 통과율 (방식별)
dead = {"momentum", "reversal", "volatility", "other"}
print("\nD2 신호 없는 카테고리(momentum·reversal·volatility·other)에 쓴 시행 비율 / size에 쓴 비율")
for m, g in t.groupby("method"):
    if m == "B_d":
        continue
    print(f"   {m:6} 죽은 카테고리 {np.mean(g.cat.isin(dead)):.2f}, size {np.mean(g.cat == 'size'):.2f}, "
          f"그 외 통과율 {g[~g.cat.isin(dead)].gate.mean():.3f}")

# D3 B_d의 통과 채우기는 무엇인가 (필드)
b = t[t.method == "B_d"]
fields = ["market_cap", "trading_value", "shares", "volume", "close", "operating_income", "net_income", "revenue", "equity", "assets", "cfo"]
print("\nD3 통과 채우기 필드 포함 비율: B_d vs 가설 방식")
for name, g in [("B_d", b[b.gate]), ("가설 방식", t[(t.method != "B_d") & t.gate])]:
    print(f"   {name:8} n={len(g):3} " + ", ".join(f"{f} {g.expr.str.contains(f).mean():.2f}" for f in fields))
print("   전체 시행 대비 market_cap 사용: B_d", round(b.expr.str.contains("market_cap").mean(), 2),
      "| 가설 방식", round(t[t.method != "B_d"].expr.str.contains("market_cap").mean(), 2))

# D4 정합성 점수와 성과 (C 이후 템플릿)
rows = []
for m in ["C_d", "D_d", "E_d", "G1_d", "H2_d"]:
    for rid in run_ids(m):
        x = templates(rid)
        if x is not None and "fidelity" in x:
            x["ir_comb"] = (6 * x.ir_net_train + 2 * x.ir_net_valid) / 8
            rows.append(x[["fidelity", "ir_comb"]])
f = pd.concat(rows)
print("\nD4 정합성 점수별 템플릿 IR_comb 중앙값·관문 통과율:")
print(f.groupby("fidelity").ir_comb.agg(n="size", med="median", gate=lambda x: np.mean(x >= .6)).round(3).to_string())

# D5 템플릿 복잡도: 노드 수·필드 슬롯 수 (B_d vs C_d)
def nodes(e):
    return e.count("(") + e.count(",") + 1
u = t.drop_duplicates(["run_id", "template"])
print("\nD5 템플릿 크기(대략적 노드 수) 중앙값:", u.groupby("method").template.apply(lambda s: s.map(nodes).median()).to_dict())
print("   필드 슬롯 수 중앙값:", u.groupby("method").template.apply(lambda s: s.str.count(r"\$F\d").median()).to_dict())
