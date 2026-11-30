"""v3 단계 판정 (방식 인자): M − V2B_d (시드 10~19, 짝지음). docs/protocol_v3.md §2·§3."""
import json, sys, warnings
M = sys.argv[1] if len(sys.argv) > 1 else "V3BC_d"
import numpy as np, pandas as pd
R = __import__("pathlib").Path(__file__).resolve().parents[1].as_posix() + "/"
A = R + "artifacts/"
base = json.load(open(R + "analysis/out/pool_V2B_d.json", encoding="utf-8"))
trt = json.load(open(R + f"analysis/out/pool_{M}.json", encoding="utf-8"))

from hte.eval.pool_metric import PoolScorer, selected
ps = PoolScorer()

def mean_corr(cands):
    if len(cands) < 2: return np.nan
    sig = [ps.signal([c]).ravel() for c in cands]
    cs = []
    for i in range(len(sig)):
        for j in range(i + 1, len(sig)):
            m = np.isfinite(sig[i]) & np.isfinite(sig[j])
            cs.append(np.corrcoef(sig[i][m], sig[j][m])[0, 1])
    return float(np.mean(cs))

def ptest(d):
    d = np.asarray(d, float); return d.mean(), d.std(ddof=1), d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))

rows = []
for s in range(10, 20):
    rb, rt = f"V2B_d_p2_s{s}", f"{M}_p3_s{s}"
    sb = json.load(open(A + f"selections_v2/{rb}.json", encoding="utf-8"))
    st = json.load(open(A + f"selections_v3/{rt}.json", encoding="utf-8"))
    tb = pd.read_parquet(A + f"runs/{rb}/templates.parquet"); tt = pd.read_parquet(A + f"runs/{rt}/templates.parquet")
    ib, it = tb[tb.op == "init"], tt[tt.op == "init"]
    kb = list(zip(ib.template, ib.t_raw.round(6))); kt = list(zip(it.template, it.t_raw.round(6)))
    same = sum(a == b for a, b in zip(kb, kt))
    smr = json.load(open(A + f"runs/{rt}/summary.json", encoding="utf-8"))["v3"]
    cb, ct = selected(sb), selected(st)
    def origin(cands, t):
        o = []
        for c in cands:
            m = t[t.template == c["template"]]
            o.append(m.op.iloc[0] if len(m) else "?")
        return sum(x == "init" for x in o)
    rows.append(dict(seed=s, pool_b=base[rb]["pool_t"], pool_t=trt[rt]["pool_t"],
                     nsel_b=len(cb), nsel_t=len(ct), corr_b=mean_corr(cb), corr_t=mean_corr(ct),
                     init_same=f"{same}/{max(len(kb), len(kt))}", replay_used=smr["replay"]["used"],
                     replay_mis=smr["replay"]["mismatch"], penalized=smr["corr_penalized"], synergy=smr["synergy_scored"],
                     selinit_b=origin(cb, tb), selinit_t=origin(ct, tt),
                     init_pool_b=round(ps.score([c for c in cb if c["template"] in set(ib.template)])["pool_t"], 3),
                     init_pool_t=round(ps.score([c for c in ct if c["template"] in set(it.template)])["pool_t"], 3)))
d = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(d.round(3).to_string(index=False))
for a, b, name in [("pool_t", "pool_b", "풀 t"), ("nsel_t", "nsel_b", "선택 수")]:
    m, sd, t = ptest(d[a] - d[b]); print(f"{name}: V2B {d[b].mean():.3f} V3 {d[a].mean():.3f} 차이 {m:+.3f} (sd {sd:.3f}, t {t:+.2f})")
print(f"평균 상관: V2B {d.corr_b.mean():.3f} V3 {d.corr_t.mean():.3f}")
print(f"초기화 출신 선택: V2B {d.selinit_b.sum()} / {d.nsel_b.sum()}, V3 {d.selinit_t.sum()} / {d.nsel_t.sum()}")
