import json,numpy as np,collections
R=__import__("pathlib").Path(__file__).resolve().parents[1].as_posix() + "/artifacts/"
sel={};
for v in "BH":
    for s in range(10,15):
        r=f"V2{v}_d_p2_s{s}"
        a=json.load(open(R+f"selections_v2/{r}.json",encoding="utf-8"))
        m=json.load(open(R+f"runs/{r}/summary.json",encoding="utf-8"))
        st=collections.Counter(c.get("status") for c in a["candidates"])
        sel[(v,s)]=a["n_selected"]
        print(r,"sel",a["n_selected"],"pass_score",a["n_pass_score"],dict(st),"| fitpass",m["fitness_pass"],"traw",m["t_raw_pass"],"kf",m["known_factor"],"flip",m["flipped"],"local",m["local"],"choices",m["choices"],"best",round(m["best_fitness"],2),"cost",round(m["llm"]["cost"],4),"sec",m["seconds_total"])
b=np.array([sel[("B",s)] for s in range(10,15)]);h=np.array([sel[("H",s)] for s in range(10,15)])
d=h-b
print("B",b,b.mean(),"H",h,h.mean(),"diff",d.mean(),"t",d.mean()/(d.std(ddof=1)/np.sqrt(5)) if d.std(ddof=1)>0 else None)
