"""방식 C 실행: 가설 → 템플릿 (B + 가설 단계), 점수 피드백, 평가 예산 B회.

    python -m hte.run.method_c --budget 200 --seed 0 [--model deepseek/deepseek-v4.1-flash]

초기 라운드는 카테고리(other 제외)를 시드로 섞어 차례로 나눠 주고, 모든 카테고리를 한 번씩 다룬 뒤에는
LLM이 점수를 보고 자유롭게 고른다.

출력 (artifacts/runs/{run_id}/): templates.parquet, hypotheses.jsonl, summary.json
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
from ..eval.template_eval import evaluate_template
from ..eval.trials import TrialLog
from ..expr.evaluate import Evaluator
from ..expr.grammar import Grammar
from ..expr.nodes import ExprError
from ..gen.hypothesis import LLMHypothesisGeneratorC, hypothesis_record
from ..llm.client import LLM

log = logging.getLogger("hte.method_c")
RUNS_DIR = ROOT / "artifacts" / "runs"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=200)
    ap.add_argument("--hyp-per-round", type=int, default=3)
    ap.add_argument("--templates-per-hyp", type=int, default=2)
    ap.add_argument("--min-fidelity", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--role", default="primary")
    ap.add_argument("--model", default=None)
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    cfg = load_yaml("eval.yaml")
    run_id = args.run_id or f"C_s{args.seed}_{time.strftime('%Y%m%d_%H%M')}"
    out_dir = RUNS_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    g, panels = Grammar(), Panels.load()
    data = EvalData.build(panels)
    ev = Evaluator.from_panels(g, panels, rows=data.rows)
    llm = LLM.from_config(args.role, model=args.model, run_id=run_id)
    gen = LLMHypothesisGeneratorC(g, llm, templates_per_hypothesis=args.templates_per_hyp,
                                  min_combinations=cfg["min_fill_combinations"], min_fidelity=args.min_fidelity)
    trials = TrialLog(run_id, "C")
    rng = np.random.default_rng(args.seed)
    init_queue = [c for c in gen.categories if c != "other"]
    rng.shuffle(init_queue)

    history: list[dict] = []
    seen: set[str] = set()
    hyp_file = (out_dir / "hypotheses.jsonl").open("a", encoding="utf-8")
    t_eval, t_start, round_, empty = 0.0, time.time(), 0, 0
    while trials.n < args.budget:
        round_ += 1
        forced = [init_queue.pop(0) for _ in range(min(args.hyp_per_round, len(init_queue)))] or None
        hyps, pairs = gen.round(args.hyp_per_round, history, seen, round_, forced, seed=args.seed * 1000 + round_)
        for h in hyps:
            hyp_file.write(json.dumps(hypothesis_record(h), ensure_ascii=False) + "\n")
        hyp_file.flush()
        if not pairs:
            empty += 1
            log.warning("라운드 %d: 평가할 템플릿이 없다 (가설 %d개)", round_, len(hyps))
            if empty >= 5 and not history:
                raise RuntimeError("LLM이 평가할 템플릿을 만들지 못한다")
            continue
        for p in pairs:
            if trials.n >= args.budget:
                break
            h, t = p.hypothesis, p.template
            t0 = time.time()
            try:
                r = evaluate_template(t, g, ev, data, cfg, rng, trials, max_fills=args.budget - trials.n,
                                      sign=h.sign, round=round_, model=llm.model,
                                      hypothesis=hypothesis_record(h), fidelity=p.fidelity)
            except ExprError as e:
                log.warning("템플릿 평가 실패, 건너뛴다: %s (%s)", t.text, e)
                continue
            t_eval += time.time() - t0
            history.append({"order": len(history), "round": round_, "hypothesis_id": h.id,
                            "hypothesis_brief": h.brief(), "category": h.category, "direction": h.direction,
                            "horizon": h.horizon, "fidelity": p.fidelity, "fidelity_reason": p.fidelity_reason,
                            "slots": {k: s.spec for k, s in t.slots.items()},
                            **{k: v for k, v in r.items()}})
        best = max((x["score"] for x in history if x["score"] == x["score"]), default=float("nan"))
        log.info("라운드 %d%s: 가설 %d, 템플릿 %d개 누적, 시행 %d/%d, 최고 %.3f, LLM $%.4f",
                 round_, " (카테고리 지정)" if forced else "", len(hyps), len(history), trials.n, args.budget,
                 best, llm.totals["cost"])
        pd.DataFrame(history).assign(slots=lambda d: d["slots"].map(json.dumps)).to_parquet(
            out_dir / "templates.parquet", index=False)
    hyp_file.close()

    s = gen.stats
    fs = Counter(s.fidelity_scores)
    summary = {"run_id": run_id, "method": "C", "model": llm.model, "seed": args.seed, "budget": args.budget,
               "trials": trials.n, "templates": len(history), "hypotheses": gen.next_id, "rounds": round_,
               "categories_version": gen.categories_version,
               "category_counts": dict(Counter(x["category"] for x in history)),
               "seconds_total": round(time.time() - t_start, 1), "seconds_eval": round(t_eval, 1),
               "llm": {k: round(v, 6) if isinstance(v, float) else v for k, v in llm.totals.items()},
               "gen": {"hyp_requested": s.hyp_requested, "hyp_returned": s.hyp_returned, "hyp_valid": s.hyp_valid,
                       "tmpl_returned": s.tmpl_returned, "tmpl_valid_first": s.tmpl_valid_first,
                       "tmpl_valid_after_repair": s.tmpl_valid_after_repair, "tmpl_invalid": s.tmpl_invalid,
                       "duplicates": s.duplicates, "fidelity_dropped": s.fidelity_dropped,
                       "fidelity_hist": {int(k): v for k, v in sorted(fs.items())}, "error_examples": s.errors[:20]},
               "best_score": max((x["score"] for x in history if x["score"] == x["score"]), default=None)}
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    log.info("완료 → %s\n%s", out_dir, json.dumps({k: summary[k] for k in ("trials", "templates", "hypotheses",
                                                                         "seconds_total", "llm", "best_score",
                                                                         "category_counts")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
