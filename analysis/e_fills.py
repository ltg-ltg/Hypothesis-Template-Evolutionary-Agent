"""E. 채우기 분산: 템플릿 점수의 신뢰도(반분), 템플릿 안/사이 분산, 중앙값이 숨기는 통과 채우기."""
import json
import numpy as np
import pandas as pd
from common import all_trials

t = all_trials(["B_d", "C_d", "D_d", "E_d", "G1_d", "G2_d", "G3_d", "H1_d", "H2_d"])
irn = lambda s: s.map(lambda d: d.get("ir_net") if isinstance(d, dict) and d.get("ir_net") is not None else np.nan)
t["ir_comb"] = (6 * irn(t.train) + 2 * irn(t.valid)) / 8
t["key"] = t.run_id + "|" + t.template + "|" + t.slots.map(lambda s: json.dumps(s, sort_keys=True)) + "|" + t.sign.fillna(1).astype(str)
g = t.groupby("key")
sizes = g.size()
k5 = t[t.key.isin(sizes[sizes >= 4].index)].copy()
k5["i"] = k5.groupby("key").cumcount()
print("템플릿", t.key.nunique(), "| 채우기 4개 이상", k5.key.nunique())

# E1 분산 분해
within = k5.groupby("key").ir_comb.var().median()
between = k5.groupby("key").ir_comb.mean().var()
print(f"E1 IR_comb 분산: 템플릿 안(중앙) {within:.3f}, 템플릿 사이 {between:.3f}, ICC≈{between/(between+within):.2f}")

# E2 반분 신뢰도: 채우기 짝수번 vs 홀수번 평균
a = k5[k5.i % 2 == 0].groupby("key").ir_comb.median()
b = k5[k5.i % 2 == 1].groupby("key").ir_comb.median()
j = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
r = np.corrcoef(j.a, j.b)[0, 1]
print(f"E2 반분 상관 {r:.2f} → 5채우기 중앙값 신뢰도(스피어만-브라운) ≈ {2*r/(1+r):.2f}")
print("   (C의 부모→자식 기울기 0.33과 비교: 측정 잡음만으로 생기는 회귀 = 1 − 신뢰도)")

# E3 기준 채우기(첫 번째) vs 나머지
ref = k5[k5.i == 0].set_index("key").ir_comb
rest = k5[k5.i > 0].groupby("key").ir_comb.median()
j = pd.concat([ref, rest], axis=1, keys=["ref", "rest"]).dropna()
print(f"E3 기준 채우기 − 나머지 중앙값: {np.median(j.ref - j.rest):+.3f}, 기준이 더 좋은 비율 {np.mean(j.ref > j.rest):.2f}")

# E4 숨은 통과: 통과 채우기가 있는데 중앙값은 못 미치는 템플릿
agg = k5.groupby("key").ir_comb.agg(["median", "max", lambda x: np.mean(x >= 0.6)])
agg.columns = ["med", "max", "frac"]
print(f"E4 통과 채우기(IR_comb≥0.6)가 하나 이상인 템플릿 {np.mean(agg['max'] >= .6):.3f}, 중앙값 통과 {np.mean(agg.med >= .6):.3f}")
print("   통과 채우기 비율 분포 (통과 채우기 있는 템플릿):", agg[agg["max"] >= .6].frac.round(1).value_counts().sort_index().to_dict())

# E5 슬롯의 필드 폭과 중앙값-최대 차이
def width(s):
    return sum(len(v.get("fields", [])) or 3 for v in s.values() if "fields" in v or "info_types" in v)
t1 = t.drop_duplicates("key").set_index("key")
agg["width"] = t1.slots.map(width)
agg["gap"] = agg["max"] - agg.med
print("E5 필드 슬롯 폭별 (최대−중앙값 차이, 중앙값 통과율):")
print(agg.groupby(pd.cut(agg.width, [0, 2, 4, 6, 10, 99]), observed=True).agg(n=("gap", "size"), gap=("gap", "median"),
      med_pass=("med", lambda x: np.mean(x >= .6)), any_pass=("max", lambda x: np.mean(x >= .6))).round(3).to_string())
