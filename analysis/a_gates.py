"""A. 관문 보정: 점수(= min(IR_train, IR_valid)) · 채택 신호 · Newey-West t의 관계."""
import numpy as np
import pandas as pd

from common import YEARS, score_of, selections

s = selections()
s = s[s["t_combined"].notna() & s["ir_net_train"].notna() & s["ir_net_valid"].notna()].copy()
s["ir_comb"] = (YEARS["train"] * s.ir_net_train + YEARS["valid"] * s.ir_net_valid) / sum(YEARS.values())
s["t_iid"] = s.ir_comb * np.sqrt(sum(YEARS.values()))           # 자기상관 없을 때 기대 t
s["score_adopted"] = score_of(s.ir_net_train, s.ir_net_valid)
s["pass_t"] = s.t_combined >= 1.65
print("후보", len(s), "방식", s.method.nunique())

# A1. t vs IR_comb: NW 보정 비율
c = np.polyfit(s.ir_comb, s.t_combined, 1)
ratio = (s.t_combined / s.t_iid).replace([np.inf, -np.inf], np.nan)
print(f"A1 t ≈ {c[0]:.2f}·IR_comb + {c[1]:.2f} (iid 기대 기울기 {np.sqrt(8):.2f}); t/t_iid 중앙값 {ratio[s.ir_comb > 0.2].median():.2f}")
print("   t=1.65에 해당하는 IR_comb ≈", round((1.65 - c[1]) / c[0], 3))

# A2. 후보 점수(채우기 중앙값) vs 채택 신호 점수
d = s.score_adopted - s.score
print(f"A2 채택 신호 점수 − 후보 점수: 중앙값 {d.median():+.3f}, 평균 {d.mean():+.3f}, 양수 비율 {(d > 0).mean():.2f}")
print("   채택 채우기 수 분포:", s.adopted_exprs.map(len).value_counts().sort_index().to_dict())

# A3. t 실패의 원인: 학습 IR vs 검증 IR (점수 0.2 이상 후보)
hi = s[s.score >= 0.2]
for name, g in hi.groupby("pass_t"):
    print(f"A3 pass_t={name}: n={len(g)}, IR_train 중앙값 {g.ir_net_train.median():.2f}, IR_valid {g.ir_net_valid.median():.2f}, "
          f"train<valid 비율 {(g.ir_net_train < g.ir_net_valid).mean():.2f}")
f = hi[~hi.pass_t]
print("   t 실패(점수≥0.2) 중 IR_train이 결정(< IR_valid):", round((f.ir_net_train < f.ir_net_valid).mean(), 2),
      "| IR_train 분위:", f.ir_net_train.quantile([.25, .5, .75]).round(2).tolist())

# A4. 어떤 단일 변수가 t 통과를 가장 잘 가르는가
def roc_auc_score(y, x):
    r = pd.Series(np.asarray(x)).rank().to_numpy(); y = np.asarray(y, bool)
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())
for col in ["score", "score_adopted", "ir_net_train", "ir_net_valid", "ir_comb"]:
    print(f"A4 AUC(pass_t | {col}) = {roc_auc_score(s.pass_t, s[col]):.3f}")

# A5. 방식별: 점수 통과 → t 통과 비율, 통과 후보의 IR_train/valid
g = s.groupby("method").agg(n=("score", "size"), pass_t=("pass_t", "mean"), ir_tr=("ir_net_train", "median"),
                            ir_va=("ir_net_valid", "median"))
print(g.round(2).to_string())
