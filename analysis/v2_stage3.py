import json,collections,numpy as np,pandas as pd
R=__import__("pathlib").Path(__file__).resolve().parents[1].as_posix() + "/artifacts/"
S=range(10,20); sel={}; aux=collections.defaultdict(list)
for m in ("V2B","V2BL"):
    for s in S:
        r=f"{m}_d_p2_s{s}"
        a=json.load(open(R+f"selections_v2/{r}.json",encoding="utf-8"))
        sm=json.load(open(R+f"runs/{r}/summary.json",encoding="utf-8"))
        sel[(m,s)]=a["n_selected"]
        aux[m].append(dict(pass_tau=a["n_pass_score"],fitpass=sm["fitness_pass"],cost=sm["llm"]["cost"],sec=sm["seconds_total"],
                           local=sm["choices"].get("local",0),local_made=sm["local"]["made"],
                           novelty_fail=sum(c.get("status")=="fail_novelty" for c in a["candidates"])))
        print(r,"sel",a["n_selected"],"pass",a["n_pass_score"],"fitpass",sm["fitness_pass"],"local",sm["local"],"choices",sm["choices"])
b=np.array([sel[("V2B",s)] for s in S]);x=np.array([sel[("V2BL",s)] for s in S]);d=x-b
print("V2B",b,b.mean(),"V2BL",x,x.mean(),"diff",d.mean(),"sd",d.std(ddof=1).round(3),"t",round(d.mean()/(d.std(ddof=1)/np.sqrt(len(d))),3))
for half,ss in (("10-14",slice(0,5)),("15-19",slice(5,10))):
    print(half,"V2B",b[ss].mean(),"V2BL",x[ss].mean())
for m in aux: print(m,pd.DataFrame(aux[m]).mean().round(3).to_dict())
rows=[]
for s in S:
    t=pd.read_parquet(R+f"runs/V2BL_d_p2_s{s}/templates.parquet")
    for _,c in t[t.op=="local"].iterrows():
        p=t.iloc[c.parents[0]]
        rows.append(dict(seed=s,desc=c.rationale,fp=p.score,fc=c.score,d=c.score-p.score))
df=pd.DataFrame(rows); print(df.round(2).to_string())
df["kind"]=df.desc.str.split(":").str[0]+":"+df.desc.str.extract(r"(rank->zscore|zscore->rank)",expand=False).fillna("other")
print("n",len(df),"improved",round((df.d>0).mean(),2),"equal",round((df.d.abs()<1e-9).mean(),2),"median d",round(df.d.median(),2))
print(df.groupby("kind").d.agg(["count","median",lambda v:(v>0).mean()]).round(2))
print("child>=1.65 & parent<1.65",((df.fc>=1.65)&(df.fp<1.65)).sum())
