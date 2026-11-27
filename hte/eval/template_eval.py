"""템플릿 하나를 K번 채워 평가한다 (대조군·모든 방식 공통 절차).

점수 = K번 채운 score의 중앙값. 채우기마다 시행 로그에 남긴다 (B에 포함).
"""
from __future__ import annotations

import time

import numpy as np

from ..expr.evaluate import Evaluator
from ..expr.grammar import Grammar, Template
from ..expr.nodes import ExprError
from .metrics import EvalData, score
from .trials import TrialLog


def check_fill_space(t: Template, min_combinations: int) -> None:
    """슬롯 조합 수 하한. 조합이 너무 적으면 K번 채우기의 중앙값이 강건성 검사 역할을 못 한다."""
    n = t.n_combinations()
    if n < min_combinations:
        sizes = {f"${k}": len(s.allowed) for k, s in t.slots.items()}
        raise ExprError(f"슬롯 조합이 {n}개뿐이다 (하한 {min_combinations}, 슬롯별 허용 값 수 {sizes}). "
                        "필드 슬롯에 같은 정보 유형의 필드를 여러 개 주거나 윈도우 슬롯의 허용 목록을 넓혀라")


def evaluate_template(t: Template, g: Grammar, ev: Evaluator, data: EvalData, cfg: dict,
                      rng: np.random.Generator, trials: TrialLog | None = None, max_fills: int | None = None,
                      sign: int = 1, **log_extra) -> dict:
    """템플릿 하나를 K번 채워 평가한다. 채우기마다 시행 로그에 남긴다.

    max_fills: 남은 평가 예산. K보다 작으면 그만큼만 채운다 (예산 초과 방지).
    sign: 신호에 곱할 부호. 가설 방식(C 이후)은 템플릿이 "특성의 크기"를 재고, 가설의 기대 방향을 여기서 적용한다.
    """
    if sign not in (1, -1):
        raise ValueError("sign은 1 또는 -1")
    k = cfg["k"] if max_fills is None else max(0, min(cfg["k"], max_fills))
    fills = g.sample_fills(t, k, rng) if k > 0 else []
    ref = g.reference_fill(t)
    rows = []
    for i, a in enumerate(fills):
        t0 = time.time()
        node = g.fill(t, a)
        sig = ev.evaluate(node)
        if sign == -1:
            sig = -sig
        mt, mv = data.metrics(sig, "train"), data.metrics(sig, "valid")
        sc = score(mt, mv, cfg)
        rows.append({"score": sc, "train": mt, "valid": mv})
        if trials is not None:
            trials.log(template=t.text, slots={k: s.spec for k, s in t.slots.items()},
                       structure_key=g.structure_key(t.expr), fill=a, fill_kind="reference" if a == ref else "random",
                       expr=node.text, alpha_id=g.alpha_id(node), sign=sign, score=sc, train=mt, valid=mv,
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
