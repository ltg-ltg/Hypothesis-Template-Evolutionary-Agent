"""대조군 기준선: 같은 문법의 무작위 템플릿을 후보와 같은 절차(K번 채워 중앙값)로 평가한다.

    python -m hte.run.control --n 500 --seed 0

출력
    artifacts/control/{run_id}.parquet   템플릿별 요약 (점수 = K번 채운 score의 중앙값)
    artifacts/trials/{run_id}.jsonl      채우기별 시행 로그 (B에 포함)

구간 갱신 때만 다시 만든다. 후보의 통과 기준은 이 분포의 상위 분위로 정한다.

자유 형식 경로의 대조군 (--freeform, 5단계 H3): 무작위 템플릿을 무작위로 한 번 채운 완성 수식을
자유 형식 후보와 같은 절차(원래 수식 + 윈도우 섭동 변형, 중앙값)로 평가한다. 윈도우가 없거나 섭동 변형이
부족한 수식은 건너뛴다 (자유 형식 경로도 그런 수식은 받지 않는다).
    python -m hte.run.control --freeform --n 125 --seed 20 --run-id control_ff_v1_s20
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import ROOT, load_yaml
from ..data.panels import Panels
from ..eval.metrics import EvalData
from ..eval.template_eval import evaluate_expr, evaluate_template
from ..eval.trials import TrialLog
from ..expr.evaluate import Evaluator
from ..expr.grammar import Grammar
from ..expr.nodes import ExprError
from ..gen.random_template import RandomTemplateGenerator

log = logging.getLogger("hte.control")
OUT_DIR = ROOT / "artifacts" / "control"
RUNS_DIR = ROOT / "artifacts" / "runs"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500, help="무작위 템플릿 수")
    ap.add_argument("--budget", type=int, default=None, help="평가 예산 (주면 시행 수로 멈춘다: 방식 R)")
    ap.add_argument("--method", default="control", help="control = 대조군 기준선, R = 무작위 탐색 방식")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--freeform", action="store_true", help="자유 형식 경로의 대조군 (섭동 중앙값)")
    args = ap.parse_args()
    if args.freeform and (args.method != "control" or args.budget is not None):
        raise SystemExit("--freeform은 대조군 전용")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    run_id = args.run_id or f"control_s{args.seed}_{time.strftime('%Y%m%d_%H%M')}"
    cfg = load_yaml("eval.yaml")
    g, panels = Grammar(), Panels.load()
    data = EvalData.build(panels)
    ev = Evaluator.from_panels(g, panels, rows=data.rows)
    rng = np.random.default_rng(args.seed)
    gen = RandomTemplateGenerator(g, rng, min_combinations=cfg["min_fill_combinations"])
    trials = TrialLog(run_id, args.method)
    out_dir = Path(args.out_dir) if args.out_dir else (OUT_DIR if args.method == "control" else RUNS_DIR / run_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / (f"{run_id}.parquet" if args.method == "control" else "templates.parquet")
    n_max = args.n if args.budget is None else 10 ** 9

    rows, t0, n_skipped = [], time.time(), 0
    for i in range(n_max):
        if args.budget is not None and trials.n >= args.budget:
            break
        t = gen.generate()
        left = None if args.budget is None else args.budget - trials.n
        if args.freeform:
            while True:
                fill = g.sample_fills(t, 1, rng, include_reference=False)
                try:
                    node = g.fill(t, fill[0]) if fill else None
                    r = evaluate_expr(node, g, ev, data, cfg, rng, trials, n_perturb=cfg["k"] - 1,
                                      seed=args.seed) if node is not None else None
                except ExprError:
                    r = None
                if r is not None:
                    break
                n_skipped += 1
                t = gen.generate()
            rows.append({"idx": i, "order": i, "slots": json.dumps({}), "source_template": t.text, **r})
        else:
            r = evaluate_template(t, g, ev, data, cfg, rng, trials, max_fills=left, seed=args.seed)
            rows.append({"idx": i, "order": i, "slots": json.dumps({k: s.spec for k, s in t.slots.items()}), **r})
        if (i + 1) % 10 == 0 or i + 1 == args.n:
            pd.DataFrame(rows).to_parquet(out, index=False)
            sc = pd.Series([r["score"] for r in rows])
            log.info("%d/%d 템플릿, 시행 %d회, %.0fs. 점수 중앙값 %.3f, 상위 10%% %.3f",
                     i + 1, args.n, trials.n, time.time() - t0, sc.median(), sc.quantile(0.9))
    pd.DataFrame(rows).to_parquet(out, index=False)
    sc = pd.Series([r["score"] for r in rows]).dropna()
    log.info("완료 → %s. 점수 분위: %s%s", out,
             {q: round(float(sc.quantile(q)), 3) for q in (0.5, 0.9, 0.95, 0.99)},
             f", 섭동 불가로 건너뛴 수식 {n_skipped}개" if args.freeform else "")


if __name__ == "__main__":
    main()
