"""템플릿 하나를 K번 채워 평가한다 (대조군·모든 방식 공통 절차).

점수 = K번 채운 score의 중앙값. 채우기마다 시행 로그에 남긴다 (B에 포함).
"""
from __future__ import annotations

import time

import numpy as np

from ..expr.evaluate import Evaluator
from ..expr.grammar import Grammar, Template
from .metrics import EvalData, score
from .trials import TrialLog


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
