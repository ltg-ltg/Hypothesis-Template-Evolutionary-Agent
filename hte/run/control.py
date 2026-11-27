"""대조군 기준선: 같은 문법의 무작위 템플릿을 후보와 같은 절차(K번 채워 중앙값)로 평가한다.

    python -m hte.run.control --n 500 --seed 0

출력
    artifacts/control/{run_id}.parquet   템플릿별 요약 (점수 = K번 채운 score의 중앙값)
    artifacts/trials/{run_id}.jsonl      채우기별 시행 로그 (B에 포함)

구간 갱신 때만 다시 만든다. 후보의 통과 기준은 이 분포의 상위 분위로 정한다.
"""
from __future__ import annotations

import argparse
import logging
import time

import numpy as np
import pandas as pd

from ..config import ROOT, load_yaml
from ..data.panels import Panels
from ..eval.metrics import EvalData, score
from ..eval.trials import TrialLog
from ..expr.evaluate import Evaluator
from ..expr.grammar import Grammar, Template
from ..gen.random_template import RandomTemplateGenerator

log = logging.getLogger("hte.control")
OUT_DIR = ROOT / "artifacts" / "control"


def evaluate_template(t: Template, g: Grammar, ev: Evaluator, data: EvalData, cfg: dict,
                      rng: np.random.Generator, trials: TrialLog | None = None, **log_extra) -> dict:
    """템플릿 하나를 K번 채워 평가한다. 채우기마다 시행 로그에 남긴다."""
    fills = g.sample_fills(t, cfg["k"], rng)
    rows = []
    for i, a in enumerate(fills):
        t0 = time.time()
        node = g.fill(t, a)
        sig = ev.evaluate(node)
        mt, mv = data.metrics(sig, "train"), data.metrics(sig, "valid")
        sc = score(mt, mv, cfg)
        rows.append({"score": sc, "train": mt, "valid": mv})
        if trials is not None:
            trials.log(template=t.text, slots={k: s.spec for k, s in t.slots.items()},
                       structure_key=g.structure_key(t.expr), fill=a, fill_kind="reference" if i == 0 else "random",
                       expr=node.text, alpha_id=g.alpha_id(node), score=sc, train=mt, valid=mv,
                       eval_sec=round(time.time() - t0, 2), **log_extra)
    scores = np.array([r["score"] for r in rows], dtype=float)

    def med(seg, key):
        return float(np.nanmedian([r[seg].get(key, np.nan) for r in rows])) if rows else np.nan

    with np.errstate(all="ignore"):
        return {"template": t.text, "structure_key": g.structure_key(t.expr), "n_fills": len(rows),
                "n_valid_fills": int(np.isfinite(scores).sum()),
                "score": float(np.nanmedian(scores)) if np.isfinite(scores).any() else np.nan,
                "score_ref": float(scores[0]) if len(scores) else np.nan,
                "score_spread": float(np.nanstd(scores)) if np.isfinite(scores).sum() > 1 else np.nan,
                "ir_net_train": med("train", "ir_net"), "ir_net_valid": med("valid", "ir_net"),
                "ic_train": med("train", "ic_mean"), "ic_valid": med("valid", "ic_mean"),
                "turnover_valid": med("valid", "turnover"), "coverage_valid": med("valid", "coverage")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500, help="무작위 템플릿 수")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    run_id = args.run_id or f"control_s{args.seed}_{time.strftime('%Y%m%d_%H%M')}"
    cfg = load_yaml("eval.yaml")
    g, panels = Grammar(), Panels.load()
    data = EvalData.build(panels)
    ev = Evaluator.from_panels(g, panels, rows=data.rows)
    rng = np.random.default_rng(args.seed)
    gen = RandomTemplateGenerator(g, rng)
    trials = TrialLog(run_id, "control")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{run_id}.parquet"

    rows, t0 = [], time.time()
    for i in range(args.n):
        t = gen.generate()
        rows.append({"idx": i, **evaluate_template(t, g, ev, data, cfg, rng, trials, seed=args.seed)})
        if (i + 1) % 10 == 0 or i + 1 == args.n:
            pd.DataFrame(rows).to_parquet(out, index=False)
            sc = pd.Series([r["score"] for r in rows])
            log.info("%d/%d 템플릿, 시행 %d회, %.0fs. 점수 중앙값 %.3f, 상위 10%% %.3f",
                     i + 1, args.n, trials.n, time.time() - t0, sc.median(), sc.quantile(0.9))
    sc = pd.Series([r["score"] for r in rows]).dropna()
    log.info("완료 → %s. 점수 분위: %s", out,
             {q: round(float(sc.quantile(q)), 3) for q in (0.5, 0.9, 0.95, 0.99)})


if __name__ == "__main__":
    main()
