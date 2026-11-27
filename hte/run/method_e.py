"""방식 E 실행: D + 계통 선택·중복 억제·카테고리 비중 관리, 평가 예산 B회.

    python -m hte.run.method_e --budget 200 --seed 0 [--model deepseek/deepseek-v4.1-flash]

D와 다른 점 (config/diversity.yaml, 통과 판정은 그대로)
- 활성 풀: 신호 상관 |ρ| ≥ 0.7이면 점수가 낮은 쪽을 뺀다. 빠진 개체는 기록·반성 메모리에 남고 부모가 되지 않는다.
- 부모 선택: 계통을 먼저 고르고(순위 가중 ÷ √계통 크기) 그 안에서 토너먼트. 토너먼트 점수는 구조 유사도 감점.
- 교차의 두 번째 부모는 다른 계통에서. 라운드마다 교차 1개를 항상 둔다.
- 자주 나온 부분 트리(깊이 2 이상) 상위 3개를 변이·교차에서 금지 (코드가 검사).
- 새 가설 주입(변이 하나를 대체): 정체(최고 점수가 3라운드 동안 그대로)이거나 한 카테고리가 30%를 넘을 때.
  카테고리 초과면 가장 적은 카테고리로 지정한다.
초기화는 C·D와 같다.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from collections import Counter

import numpy as np
import pandas as pd

from ..config import ROOT, load_yaml
from ..data.panels import Panels
from ..eval.metrics import EvalData
from ..eval.selection import control_threshold
from ..eval.template_eval import evaluate_template
from ..eval.trials import TrialLog
from ..expr.evaluate import Evaluator
from ..expr.grammar import Grammar
from ..expr.nodes import ExprError
from ..gen.diagnostics import Diagnoser, ReflectionMemory, most_similar
from ..gen.diversity import DiversityManager
from ..gen.evolve import LLMEvolverD
from ..gen.hypothesis import LLMHypothesisGeneratorC, hypothesis_record
from ..gen.prompts import slots_to_text
from ..llm.client import LLM

log = logging.getLogger("hte.method_e")
RUNS_DIR = ROOT / "artifacts" / "runs"
DROP = ("template", "hypothesis", "reb_ranks", "similar")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=200)
    ap.add_argument("--hyp-per-round", type=int, default=3)
    ap.add_argument("--templates-per-hyp", type=int, default=2)
    ap.add_argument("--children", type=int, default=3)
    ap.add_argument("--tournament", type=int, default=3)
    ap.add_argument("--stagnation", type=int, default=3)
    ap.add_argument("--min-fidelity", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--role", default="primary")
    ap.add_argument("--model", default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--init-rounds", type=int, default=None, help="스모크 테스트용 (프로토콜에서는 쓰지 않는다)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    cfg, protocol = load_yaml("eval.yaml"), load_yaml("protocol.yaml")
    run_id = args.run_id or f"E_s{args.seed}_{time.strftime('%Y%m%d_%H%M')}"
    out_dir = RUNS_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    g, panels = Grammar(), Panels.load()
    data = EvalData.build(panels)
    ev = Evaluator.from_panels(g, panels, rows=data.rows)
    llm = LLM.from_config(args.role, model=args.model, run_id=run_id)
    cgen = LLMHypothesisGeneratorC(g, llm, templates_per_hypothesis=args.templates_per_hyp,
                                   min_combinations=cfg["min_fill_combinations"], min_fidelity=args.min_fidelity)
    evo = LLMEvolverD(cgen)
    tau, _, _ = control_threshold(protocol["control"]["runs"], args.budget, protocol["control"]["quantile_cap"])
    diag = Diagnoser(tau, protocol["selection"]["min_t"])
    memory = ReflectionMemory(diag.recent)
    trials = TrialLog(run_id, "E")
    rng = np.random.default_rng(args.seed)
    dm = DiversityManager(g, rng)
    init_queue = [c for c in cgen.categories if c != "other"]
    rng.shuffle(init_queue)
    if args.init_rounds is not None:
        init_queue = init_queue[: args.init_rounds * args.hyp_per_round]

    pool: list[dict] = []
    c_history: list[dict] = []
    seen: set[str] = set()
    hyp_file = (out_dir / "hypotheses.jsonl").open("a", encoding="utf-8")
    div_file = (out_dir / "diversity.jsonl").open("a", encoding="utf-8")

    def evaluate(h, t, fidelity, op, parents, round_, rationale=""):
        try:
            r = evaluate_template(t, g, ev, data, cfg, rng, trials, max_fills=args.budget - trials.n, sign=h.sign,
                                  details=True, round=round_, model=llm.model, hypothesis=hypothesis_record(h),
                                  fidelity=fidelity, op=op, parents=parents)
        except ExprError as e:
            log.warning("템플릿 평가 실패, 건너뛴다: %s (%s)", t.text, e)
            return None
        if not r.get("n_fills"):
            return None
        ind = {**r, "id": len(pool), "round": round_, "op": op, "parents": parents, "hypothesis": h, "template": t,
               "slots_text": slots_to_text({k: s.spec for k, s in t.slots.items()}), "fidelity": fidelity,
               "rationale": rationale}
        ind["lineage"] = pool[parents[0]]["lineage"] if parents else ind["id"]
        ind["max_corr"], ind["similar"] = most_similar(r["reb_ranks"], pool)
        ind["failure"] = diag.classify(r, ind["max_corr"])
        pool.append(ind)
        memory.add(ind)
        ind["dedupe"] = dm.add(ind)
        c_history.append({"hypothesis_id": h.id, "hypothesis_brief": h.brief(), "score": r["score"]})
        hyp_file.write(json.dumps({**hypothesis_record(h), "individual": ind["id"], "op": op, "parents": parents},
                                  ensure_ascii=False) + "\n")
        return ind

    def fit(p):
        return p["score"] if p["score"] == p["score"] else -np.inf

    def inject(round_, seed, category):
        hyps = cgen.propose(1, c_history, round_, [category] if category else None, seed)
        pairs = cgen.translate(hyps, seen, seed)[:1] if hyps else []
        forb = dm.forbidden()
        ok = []
        for h, t in pairs:
            try:
                dm.check_forbidden(t.expr, forb)
                ok.append((h, t))
            except ExprError:
                pass
        return [(p.hypothesis, p.template, p.fidelity, "inject", []) for p in cgen.fidelity(ok, seed)]

    t_start, round_, best_hist = time.time(), 0, []
    while trials.n < args.budget:
        round_ += 1
        seed = args.seed * 1000 + round_
        if init_queue or not dm.active:                   # 1. 초기화 (C·D와 같음)
            forced = [init_queue.pop(0) for _ in range(min(args.hyp_per_round, len(init_queue)))] or None
            _, pairs = cgen.round(args.hyp_per_round, c_history, seen, round_, forced, seed=seed)
            for p in pairs:
                if trials.n >= args.budget:
                    break
                evaluate(p.hypothesis, p.template, p.fidelity, "init", [], round_)
            kind = "초기화"
        else:                                             # 2. 진화
            stagnant = len(best_hist) > args.stagnation and best_hist[-1] <= best_hist[-1 - args.stagnation]
            over_cat = dm.category_to_inject(list(cgen.categories))
            forb = dm.forbidden()
            check = lambda e: dm.check_forbidden(e, forb)
            children = []
            for i in range(args.children):
                last = i == args.children - 1
                if i == 0 and (stagnant or over_cat):     # 새 가설 주입은 변이 하나를 대체
                    children += inject(round_, seed, over_cat)
                    continue
                if last and len({p["lineage"] for p in dm.active}) >= 2:
                    p1 = dm.pick_parent(args.tournament)
                    p2 = dm.pick_parent(args.tournament, exclude_lineage=p1["lineage"])
                    child = evo.crossover(p1, p2, memory.text(), round_, seen, seed, forb, check) if p2 else None
                else:
                    child = evo.mutate(dm.pick_parent(args.tournament), memory.text(), round_, seen, seed + 17 * i,
                                       forb, check)
                if child:
                    children.append(child)
            evo_children = [c for c in children if not isinstance(c, tuple)]
            scored = cgen.fidelity([(c.hypothesis, c.template) for c in evo_children], seed)
            keep = {id(p.template): p for p in scored}
            for c in children:
                if trials.n >= args.budget:
                    break
                if isinstance(c, tuple):
                    evaluate(*c, round_)
                elif id(c.template) in keep:
                    evaluate(c.hypothesis, c.template, keep[id(c.template)].fidelity, c.op, c.parents, round_,
                             c.rationale)
            kind = "진화" + (" (정체 → 새 가설)" if stagnant else "") + (f" (카테고리 초과 → {over_cat})" if over_cat else "")
        best = max((fit(p) for p in pool), default=-np.inf)
        best_hist.append(best)
        dmet = dm.metrics()
        div_file.write(json.dumps({"round": round_, "trials": trials.n, "forbidden": dm.forbidden(), **dmet},
                                  ensure_ascii=False) + "\n")
        div_file.flush()
        log.info("라운드 %d %s: 개체 %d (활성 %d, 계통 %d, 엔트로피 %.2f, AST 거리 %s), 시행 %d/%d, 최고 %.3f, LLM $%.4f",
                 round_, kind, len(pool), dmet["active"], dmet["lineages"], dmet["lineage_entropy"],
                 dmet["mean_ast_distance"], trials.n, args.budget, best, llm.totals["cost"])
        pd.DataFrame([{k: v for k, v in p.items() if k not in DROP} | {
            "template": p["template"].text, "category": p["hypothesis"].category,
            "hypothesis_brief": p["hypothesis"].brief(), "similar_id": p["similar"]["id"] if p["similar"] else None,
            "fills": json.dumps(p.get("fills"), ensure_ascii=False, default=str),
            "yearly": json.dumps(p.get("yearly")), "dedupe": json.dumps(p.get("dedupe"))} for p in pool]
        ).to_parquet(out_dir / "templates.parquet", index=False)
        if round_ > 200:
            raise RuntimeError("라운드가 너무 많다 (LLM이 유효한 자식을 거의 만들지 못한다)")
    hyp_file.close()
    div_file.close()

    s = cgen.stats
    summary = {"run_id": run_id, "method": "E", "model": llm.model, "seed": args.seed, "budget": args.budget,
               "trials": trials.n, "individuals": len(pool), "rounds": round_, "threshold": tau,
               "diversity_version": dm.version, "diversity": dm.metrics(),
               "ops": dict(Counter(p["op"] for p in pool)), "failures": dict(Counter(p["failure"] for p in pool)),
               "category_counts": dict(Counter(p["hypothesis"].category for p in pool)),
               "seconds_total": round(time.time() - t_start, 1),
               "llm": {k: round(v, 6) if isinstance(v, float) else v for k, v in llm.totals.items()},
               "gen_init": {"hyp_valid": s.hyp_valid, "tmpl_valid_first": s.tmpl_valid_first,
                            "tmpl_valid_after_repair": s.tmpl_valid_after_repair, "tmpl_invalid": s.tmpl_invalid,
                            "fidelity_dropped": s.fidelity_dropped},
               "gen_evo": {k: v for k, v in evo.stats.items() if k != "errors"},
               "error_examples": (s.errors + evo.stats["errors"])[:20],
               "best_score": max((p["score"] for p in pool if p["score"] == p["score"]), default=None)}
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    log.info("완료 → %s\n%s", out_dir, json.dumps({k: summary[k] for k in ("trials", "individuals", "ops", "diversity",
                                                                         "seconds_total", "llm", "best_score")},
                                                   ensure_ascii=False))


if __name__ == "__main__":
    main()
