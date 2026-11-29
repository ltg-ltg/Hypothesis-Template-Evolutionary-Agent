"""C 보충: 자식이 부모에서 얼마나 멀리 가는가 (구조 키 동일, 템플릿 동일, 정보 유형 자카드)."""
import json
import numpy as np
import pandas as pd
from common import run_ids, templates

import sys
sys.path.insert(0, "..")
from hte.expr.grammar import Grammar  # noqa: E402
G = Grammar()


def types(slots_text):
    """슬롯 허용 목록의 정보 유형 집합 (fields는 필드의 정보 유형으로)."""
    out = set()
    for x in slots_text.split("; "):
        if "∈" not in x:
            continue
        kind, vals = x.split("∈", 1)[1].split(":", 1)
        if kind == "info_types":
            out |= set(vals.split(","))
        elif kind == "fields":
            out |= {G.fields[v]["info_type"] for v in vals.split(",") if v in G.fields}
    return out


rows = []
for m in ["D_d", "E_d", "G1_d", "G2_d", "H1_d", "H2_d"]:
    for rid in run_ids(m):
        t = templates(rid).set_index("id")
        t["ir_comb"] = (6 * t.ir_net_train + 2 * t.ir_net_valid) / 8
        for i, c in t[t.op != "init"].iterrows():
            for p in (list(c.parents) if c.parents is not None else [])[:1]:
                if p not in t.index:
                    continue
                P = t.loc[p]
                a, b = types(c.slots_text), types(P.slots_text)
                rows.append({"op": c.op, "same_struct": c.structure_key == P.structure_key, "same_tmpl": c.template == P.template,
                             "jac": len(a & b) / max(len(a | b), 1), "d": c.ir_comb - P.ir_comb, "p": P.ir_comb})
d = pd.DataFrame(rows)
print(d.groupby("op").agg(n=("d", "size"), same_struct=("same_struct", "mean"), same_tmpl=("same_tmpl", "mean"),
                          info_jaccard=("jac", "median")).round(2).to_string())
hi = d[d.p >= 0.3]
print("\n부모 IR_comb≥0.3: 구조 유지 여부별 자식−부모 중앙값")
print(hi.groupby("same_struct").d.agg(["size", "median", lambda x: np.mean(x > 0)]).round(3).to_string())
