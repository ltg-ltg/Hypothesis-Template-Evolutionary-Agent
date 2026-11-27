"""방식 A 실행: GP 기준선, 평가 예산 B회.

    python -m hte.run.method_a --budget 200 --seed 0

출력 (artifacts/runs/{run_id}/): individuals.parquet, summary.json. 시행 로그: artifacts/trials/{run_id}.jsonl
"""
from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np
import pandas as pd

from ..config import ROOT, load_yaml
from ..data.panels import Panels
from ..eval.metrics import EvalData, score
from ..eval.trials import TrialLog
from ..expr.evaluate import Evaluator
from ..expr.grammar import Grammar
from ..gen.gp import GP, GPConfig

log = logging.getLogger("hte.method_a")
RUNS_DIR = ROOT / "artifacts" / "runs"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=200)
    ap.add_argument("--pop", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    cfg = load_yaml("eval.yaml")
    run_id = args.run_id or f"A_s{args.seed}_{time.strftime('%Y%m%d_%H%M')}"
    out_dir = RUNS_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    g, panels = Grammar(), Panels.load()
    data = EvalData.build(panels)
    ev = Evaluator.from_panels(g, panels, rows=data.rows)
    rng = np.random.default_rng(args.seed)
    gp = GP(g, rng, GPConfig(pop_size=args.pop))
    trials = TrialLog(run_id, "A")
    done: dict[str, dict] = {}            # alpha_id → 기록
    t_start = time.time()

    def evaluate(node, gen, origin):
        aid = g.alpha_id(node)
        if aid in done:
            return done[aid]["score"]
        t0 = time.time()
        sig = ev.evaluate(node)
        mt, mv = data.metrics(sig, "train"), data.metrics(sig, "valid")
        sc = score(mt, mv, cfg)
        trials.log(expr=node.text, alpha_id=aid, structure_key=g.structure_key(node), generation=gen,
                   origin=origin, score=sc, train=mt, valid=mv, eval_sec=round(time.time() - t0, 2))
        done[aid] = {"order": len(done), "generation": gen, "origin": origin, "expr": node.text, "alpha_id": aid,
                     "structure_key": g.structure_key(node), "score": sc,
                     "ir_net_train": mt.get("ir_net"), "ir_net_valid": mv.get("ir_net"),
                     "ic_train": mt.get("ic_mean"), "ic_valid": mv.get("ic_mean"),
                     "turnover_valid": mv.get("turnover")}
        return sc

    fit = lambda s: s if s == s else -np.inf
    pop = []
    while len(pop) < args.pop and trials.n < args.budget:
        n = gp.random_expr()
        pop.append((n, fit(evaluate(n, 0, "init"))))
    gen = 0
    while trials.n < args.budget:
        gen += 1
        elite = sorted(pop, key=lambda p: -p[1])[:gp.cfg.elite]
        children, stale = list(elite), 0
        while len(children) < args.pop and trials.n < args.budget and stale < 200:
            c = gp.offspring(pop)
            if c is None or g.alpha_id(c) in {g.alpha_id(x) for x, _ in children}:
                stale += 1
                continue
            children.append((c, fit(evaluate(c, gen, "offspring"))))
        pop = children
        best = max(p[1] for p in pop)
        log.info("세대 %d: 시행 %d/%d, 최고 %.3f, 중앙 %.3f", gen, trials.n, args.budget, best,
                 float(np.median([p[1] for p in pop if np.isfinite(p[1])] or [np.nan])))
        pd.DataFrame(list(done.values())).to_parquet(out_dir / "individuals.parquet", index=False)

    scores = [d["score"] for d in done.values() if d["score"] == d["score"]]
    summary = {"run_id": run_id, "method": "A", "seed": args.seed, "budget": args.budget, "trials": trials.n,
               "generations": gen, "pop": args.pop, "seconds_total": round(time.time() - t_start, 1),
               "best_score": max(scores) if scores else None}
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    log.info("완료 → %s %s", out_dir, summary)


if __name__ == "__main__":
    main()
