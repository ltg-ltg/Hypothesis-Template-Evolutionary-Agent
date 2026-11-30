"""v2 셋째 단계 사후 점검: V2BL_d의 우위가 국소 변이가 작동하기 전(초기화 라운드, 두 판의 코드가 같다)에 이미 있었는가."""
import json,pandas as pd,numpy as np
R=__import__("pathlib").Path(__file__).resolve().parents[1].as_posix() + "/artifacts/"
rows=[]
for m in ("V2B","V2BL"):
  for s in range(10,20):
    r=f"{m}_d_p2_s{s}"; t=pd.read_parquet(R+f"runs/{r}/templates.parquet")
    a=json.load(open(R+f"selections_v2/{r}.json",encoding="utf-8"))
    anc={}
    for _,p in t.iterrows():
        par=list(p.parents) if p.parents is not None else []
        anc[p.id]= p.op=="local" or any(anc.get(q,False) for q in par)
    init=t[t.op=="init"]
    selT=[c["template"] for c in a["candidates"] if c.get("status")=="selected"]
    ops=[];desc=0
    for tx in selT:
        mt=t[t.template==tx]; ops.append(mt.op.iloc[0] if len(mt) else "?"); desc+=bool(len(mt)) and any(anc[i] for i in mt.id)
    rows.append(dict(m=m,s=s,sel=len(selT),init_best=init.score.max(),init_pass=(init.score>=1.65).sum(),
                     sel_from_init=sum(o=="init" for o in ops),sel_local_desc=desc,first_local_round=t[t.op=="local"]["round"].min()))
d=pd.DataFrame(rows); print(d.to_string())
print(d.groupby("m")[["sel","init_best","init_pass","sel_from_init","sel_local_desc"]].mean().round(2))
