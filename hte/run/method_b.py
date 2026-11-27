"""방식 B 실행: LLM 템플릿 생성(가설 없음) + 점수 피드백, 평가 예산 B회.

    python -m hte.run.method_b --budget 200 --batch 6 --seed 0 [--role primary|secondary]

출력 (artifacts/runs/{run_id}/)
    templates.parquet   템플릿별 요약 (생성 순서, 점수)
    summary.json        예산·시간·LLM 호출 비용·생성 통계
    시행 로그: artifacts/trials/{run_id}.jsonl, LLM 호출: artifacts/llm_calls/{run_id}.jsonl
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
from ..eval.metrics import EvalData
from ..eval.template_eval import evaluate_template
from ..eval.trials import TrialLog
from ..expr.evaluate import Evaluator
from ..expr.grammar import Grammar
from ..expr.nodes import ExprError
from ..gen.llm_template import LLMTemplateGeneratorB
from ..llm.client import LLM

log = logging.getLogger("hte.method_b")
RUNS_DIR = ROOT / "artifacts" / "runs"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=200, help="평가 예산 B (채우기 평가 횟수)")
    ap.add_argument("--batch", type=int, default=6, help="LLM 요청당 템플릿 수")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--role", default="primary")
    ap.add_argument("--model", default=None, help="모델 이름 (주면 --role보다 우선)")
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    cfg = load_yaml("eval.yaml")
    run_id = args.run_id or f"B_{args.model or args.role}_s{args.seed}_{time.strftime('%Y%m%d_%H%M')}".replace("/", "-")
    out_dir = RUNS_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    g, panels = Grammar(), Panels.load()
    data = EvalData.build(panels)
    ev = Evaluator.from_panels(g, panels, rows=data.rows)
    llm = LLM.from_config(args.role, model=args.model, run_id=run_id)
    gen = LLMTemplateGeneratorB(g, llm, min_combinations=cfg["min_fill_combinations"])
    trials = TrialLog(run_id, "B")
    rng = np.random.default_rng(args.seed)

    history: list[dict] = []
    seen: set[str] = set()
    t_eval = 0.0
    t_start = time.time()
    round_ = 0
    while trials.n < args.budget:
        round_ += 1
        temps = gen.generate(args.batch, history, seen, seed=args.seed * 1000 + round_)
        if not temps:
            log.warning("라운드 %d: 통과한 템플릿이 없다", round_)
            if round_ > 3 and not history:
                raise RuntimeError("LLM이 유효한 템플릿을 만들지 못한다")
            continue
        for t in temps:
            if trials.n >= args.budget:
                break
            t0 = time.time()
            try:
                r = evaluate_template(t, g, ev, data, cfg, rng, trials, max_fills=args.budget - trials.n,
                                      round=round_, model=llm.model)
            except ExprError as e:                      # 템플릿 하나의 오류로 실행 전체를 멈추지 않는다
                log.warning("템플릿 평가 실패, 건너뛴다: %s (%s)", t.text, e)
                continue
            t_eval += time.time() - t0
            history.append({"order": len(history), "round": round_, "template": t.text,
                            "slots": {k: s.spec for k, s in t.slots.items()}, **{k: v for k, v in r.items() if k != "template"}})
        best = max((h["score"] for h in history if h["score"] == h["score"]), default=float("nan"))
        log.info("라운드 %d: 템플릿 %d개 누적, 시행 %d/%d, 최고 점수 %.3f, LLM $%.4f",
                 round_, len(history), trials.n, args.budget, best, llm.totals["cost"])
        pd.DataFrame(history).assign(slots=lambda d: d["slots"].map(json.dumps)).to_parquet(
            out_dir / "templates.parquet", index=False)

    s = gen.stats
    summary = {"run_id": run_id, "method": "B", "model": llm.model, "seed": args.seed, "budget": args.budget,
               "trials": trials.n, "templates": len(history), "rounds": round_,
               "seconds_total": round(time.time() - t_start, 1), "seconds_eval": round(t_eval, 1),
               "llm": {k: round(v, 6) if isinstance(v, float) else v for k, v in llm.totals.items()},
               "gen": {"requested": s.requested, "returned": s.returned, "valid_first": s.valid_first,
                       "valid_after_repair": s.valid_after_repair, "invalid": s.invalid,
                       "duplicates": s.duplicates, "error_examples": s.errors[:20]},
               "best_score": max((h["score"] for h in history if h["score"] == h["score"]), default=None)}
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    log.info("완료 → %s\n%s", out_dir, json.dumps({k: summary[k] for k in ("trials", "templates", "seconds_total",
                                                                         "seconds_eval", "llm", "best_score")},
                                                   ensure_ascii=False))


if __name__ == "__main__":
    main()
