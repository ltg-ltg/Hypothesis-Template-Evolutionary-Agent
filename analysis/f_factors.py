"""F. 신호 공간: 통과 후보가 소수의 알려진 팩터(규모·유동성 등)로 수렴하는가.

기준 팩터 IR, 후보와 기준 팩터의 순위 상관, 기준 팩터를 횡단면 회귀로 뺀 잔차 신호의 IR, 선택 후보의 유효 팩터 수.
"""
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, "..")
from common import YEARS, selections  # noqa: E402
from hte.data.panels import Panels  # noqa: E402
from hte.eval.metrics import EvalData, signal_corr  # noqa: E402
from hte.eval.selection import adopted_signal  # noqa: E402
from hte.expr.evaluate import Evaluator  # noqa: E402
from hte.expr.grammar import Grammar  # noqa: E402
from hte.expr.ops import Ops  # noqa: E402

g, panels = Grammar(), Panels.load()
data = EvalData.build(panels)
ev = Evaluator.from_panels(g, panels, rows=data.rows)
ops = Ops(g.numeric["min_periods_ratio"], g.numeric["min_cs_count"])

def m(sig):
    a, b = data.metrics(sig, "train"), data.metrics(sig, "valid")
    ta, tb = a.get("ir_net", np.nan), b.get("ir_net", np.nan)
    return {"ir_tr": ta, "ir_va": tb, "ir_comb": (6 * ta + 2 * tb) / 8, "turn": a.get("turnover", np.nan),
            "ir_gross_tr": a.get("ir_gross", np.nan)}

def ranks(sig):
    return np.vstack([data.signal_at_rebalances(sig, s) for s in ("train", "valid")])

REF = {"small_size": "neg(market_cap)", "illiquid": "neg(ts_mean(trading_value, 60))",
       "earn_yield": "div(operating_income_ttm, market_cap)", "book_to_mkt": "div(equity, market_cap)",
       "low_vol": "neg(ts_std(returns, 60))"}
ref_sig = {k: ev.evaluate(g.parse(e)) for k, e in REF.items()}
print("F1 기준 팩터 (단순 수식):")
for k, s in ref_sig.items():
    print(f"   {k:12} {REF[k]:42} " + ", ".join(f"{a} {v:+.2f}" for a, v in m(s).items()))
ref_rank = {k: ops.rank(s.astype(np.float64)) for k, s in ref_sig.items()}
ref_rr = {k: ranks(s) for k, s in ref_sig.items()}

def residual(sig, keys):
    """날짜별 횡단면 OLS: rank(sig) ~ rank(ref_k)들. 잔차 신호."""
    y = ops.rank(sig.astype(np.float64))
    X = np.stack([ref_rank[k] for k in keys], -1)
    out = np.full_like(y, np.nan)
    for i in range(y.shape[0]):
        ok = np.isfinite(y[i]) & np.isfinite(X[i]).all(-1)
        if ok.sum() < 50:
            continue
        A = np.c_[np.ones(ok.sum()), X[i][ok]]
        beta, *_ = np.linalg.lstsq(A, y[i][ok], rcond=None)
        out[i, ok] = y[i][ok] - A @ beta
    return out.astype(np.float32)

s = selections()
s = s[s.t_combined.notna()]
s = s[(s.t_combined >= 1.65)].copy()                     # 실제 관문 통과 후보
print(f"\n관문(t≥1.65) 통과 후보 {len(s)}개 (선택 {np.sum(s.status == 'selected')})")
rows, sel_rr = [], []
for _, c in s.iterrows():
    sig = adopted_signal(c.adopted_exprs, g, ev, ops)
    if c.sign == -1:
        sig = -sig
    rr = ranks(sig)
    r = {"method": c.method, "status": c.status, "ir_comb": m(sig)["ir_comb"]}
    for k in REF:
        r[f"rho_{k}"] = signal_corr(rr, ref_rr[k])
    r["resid_size"] = m(residual(sig, ["small_size"]))["ir_comb"]
    r["resid_size_liq"] = m(residual(sig, ["small_size", "illiquid"]))["ir_comb"]
    r["resid_all"] = m(residual(sig, list(REF)))["ir_comb"]
    rows.append(r)
    if c.status == "selected":
        sel_rr.append(rr)
d = pd.DataFrame(rows)
print("\nF2 기준 팩터와의 순위 상관 (중앙값, |ρ|≥0.5 비율)")
for k in REF:
    x = d[f"rho_{k}"]
    print(f"   {k:12} 중앙 {x.median():+.2f}, |ρ|≥0.5 {np.mean(x.abs() >= 0.5):.2f}")
print("\nF3 잔차 IR_comb (기준 팩터를 뺀 뒤 남는 성과)")
for col in ["ir_comb", "resid_size", "resid_size_liq", "resid_all"]:
    print(f"   {col:15} 중앙 {d[col].median():+.2f}, ≥0.6 비율 {np.mean(d[col] >= 0.6):.2f}")
print("\nF4 방식별 (관문 통과 후보)")
print(d.groupby("method").agg(n=("ir_comb", "size"), rho_size=("rho_small_size", "median"),
                              rho_illiq=("rho_illiquid", "median"), resid_all=("resid_all", "median"),
                              resid_pass=("resid_all", lambda x: np.mean(x >= 0.6))).round(2).to_string())
C = np.array([[signal_corr(a, b) for b in sel_rr] for a in sel_rr])
ev_ = np.sort(np.linalg.eigvalsh(np.nan_to_num(C)))[::-1]
print(f"\nF5 선택 후보 {len(sel_rr)}개 순위 상관 행렬: 평균 |ρ| {np.nanmean(np.abs(C[np.triu_indices(len(C), 1)])):.2f}, "
      f"고유값 상위 {np.round(ev_[:5], 1).tolist()}, 유효 팩터 수(참여비) {ev_.sum()**2 / (ev_**2).sum():.1f}")
d.to_csv("out/f_factors.csv", index=False)
