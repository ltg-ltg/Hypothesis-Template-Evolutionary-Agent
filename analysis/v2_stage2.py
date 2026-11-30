import json,collections,numpy as np,pandas as pd
R=__import__("pathlib").Path(__file__).resolve().parents[1].as_posix() + "/artifacts/"
sel={}
for m in ("V2B","V2BS"):
    for s in range(10,15):
        r=f"{m}_d_p2_s{s}"
        a=json.load(open(R+f"selections_v2/{r}.json",encoding="utf-8"))
        sm=json.load(open(R+f"runs/{r}/summary.json",encoding="utf-8"))
        st=collections.Counter(c.get("status") for c in a["candidates"])
        sel[(m,s)]=a["n_selected"]
        print(r,"sel",a["n_selected"],"pass",a["n_pass_score"],dict(st),"fitpass",sm["fitness_pass"],"smooth",sm.get("smooth"),
              "choices",sm["choices"],"best",round(sm["best_fitness"],2),"cost",round(sm["llm"]["cost"],4),"sec",sm["seconds_total"])
b=np.array([sel[("V2B",s)] for s in range(10,15)]);x=np.array([sel[("V2BS",s)] for s in range(10,15)]);d=x-b
print("V2B",b,b.mean(),"V2BS",x,x.mean(),"diff",d.mean(),"t",d.mean()/(d.std(ddof=1)/np.sqrt(5)) if d.std(ddof=1)>0 else "inf")
rows=[]
for s in range(10,15):
    t=pd.read_parquet(R+f"runs/V2BS_d_p2_s{s}/templates.parquet")
    for _,c in t[t.op=="smooth"].iterrows():
        p=t.iloc[c.parents[0]]
        rows.append(dict(seed=s,desc=c.rationale,d_fit=c.score-p.score,d_net=c.ir_net_train-p.ir_net_train,
                         d_gross=c.ir_gross_train-p.ir_gross_train,to_p=p.turnover_train,to_c=c.turnover_train,fit_c=c.score,fit_p=p.score))
    # selected candidates' ops
    a=json.load(open(R+f"selections_v2/V2BS_d_p2_s{s}.json",encoding="utf-8"))
    print(s,"selected templates:",[c["template"] for c in a["candidates"] if c.get("status")=="selected"])
df=pd.DataFrame(rows); print(df.round(2).to_string())
print("n",len(df),"improved fit",round((df.d_fit>0).mean(),2),"median d_fit",round(df.d_fit.median(),2),"d_net",round(df.d_net.median(),2),
      "d_gross",round(df.d_gross.median(),2),"turnover",round(df.to_p.median(),3),"->",round(df.to_c.median(),3),"child>=1.65",(df.fit_c>=1.65).sum())
