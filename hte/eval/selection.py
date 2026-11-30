"""최종 후보 선택 (docs/comparison_protocol.md 2·3절). 학습·검증 정보만 쓴다.

실행 하나의 시행 로그 → 후보(템플릿 또는 GP 수식) → 통과 기준 → 상관 중복 제거 → 상위 k.
"""
from __future__ import annotations

import glob
import hashlib
import json
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import ROOT
from ..expr.evaluate import Evaluator
from ..expr.grammar import Grammar
from ..expr.ops import Ops
from .metrics import EvalData, nw_t, signal_corr
from .trials import TRIALS_DIR

SELECT_SEGMENTS = ("train", "valid")
CONTROL_ENV = "HTE_CONTROL_PATTERN"   # 주면 템플릿 대조군 파일 패턴을 바꾼다 (hte.run.discover). 자유 형식 대조군은 그대로


def control_threshold(pattern: str, n_trials: int, cap: float) -> tuple[float, float, int]:
    """대조군 템플릿 점수 분포의 q 분위. q = min(cap, 1 − 1/N). 반환: (기준, q, 대조군 템플릿 수)."""
    import os
    if pattern and not pattern.startswith("control_ff"):    # 2026-11-30: 이동 구간 발굴은 배치별 대조군을 쓴다
        pattern = os.environ.get(CONTROL_ENV, pattern)
    files = sorted(glob.glob(str(ROOT / "artifacts" / "control" / f"{pattern}.parquet")))
    if not files:
        raise FileNotFoundError(f"대조군 파일이 없다: artifacts/control/{pattern}.parquet")
    scores = pd.concat([pd.read_parquet(f) for f in files])["score"].dropna()
    q = min(cap, 1 - 1 / max(n_trials, 2))
    return float(scores.quantile(q)), q, len(scores)


def load_trials(run_id: str) -> pd.DataFrame:
    path = TRIALS_DIR / f"{run_id}.jsonl"
    return pd.DataFrame([json.loads(line) for line in path.open(encoding="utf-8")])


def candidates_from_trials(trials: pd.DataFrame) -> pd.DataFrame:
    """후보 표: candidate_key, kind(template|formula), template, slots, fills[(expr, score)], score."""
    rows = []
    sc = trials["score"].astype(float)
    trials = trials.assign(score=sc)
    if "template" in trials and trials["template"].notna().any():
        trials = trials.assign(_key=trials["template"] + "|" + trials["slots"].map(lambda s: json.dumps(s, sort_keys=True)))
        if "sign" not in trials:
            trials = trials.assign(sign=1)
        trials = trials.assign(sign=trials["sign"].fillna(1).astype(int),
                               _key=trials["_key"] + "|" + trials["sign"].fillna(1).astype(int).astype(str))
        for key, grp in trials.groupby("_key", sort=False):
            fills = list(zip(grp["expr"], grp["score"]))
            hyp = grp["hypothesis"].iloc[0] if "hypothesis" in grp else None
            ff = "path" in grp and grp["path"].iloc[0] == "freeform"
            rows.append({"candidate_key": key, "kind": "freeform" if ff else "template", "template": grp["template"].iloc[0],
                         "sign": int(grp["sign"].iloc[0]),
                         "hypothesis": hyp if isinstance(hyp, dict) else None,
                         "slots": grp["slots"].iloc[0], "structure_key": grp["structure_key"].iloc[0],
                         "fills": fills, "n_fills": len(fills),
                         "score": float(np.nanmedian(grp["score"])) if grp["score"].notna().any() else np.nan,
                         "first_trial": int(grp["trial"].min())})
    else:
        for _, r in trials.drop_duplicates("alpha_id").iterrows():
            rows.append({"candidate_key": r["alpha_id"], "kind": "formula", "template": None, "slots": None,
                         "sign": 1, "hypothesis": None,
                         "structure_key": r["structure_key"], "fills": [(r["expr"], r["score"])], "n_fills": 1,
                         "score": r["score"], "first_trial": int(r["trial"])})
    return pd.DataFrame(rows)


def candidate_id(exprs: list[str]) -> str:
    return hashlib.sha1("\n".join(sorted(exprs)).encode()).hexdigest()[:12]


@dataclass
class Adopted:
    exprs: list[str]
    signal: np.ndarray
    metrics: dict = field(default_factory=dict)
    t_combined: float = float("nan")
    reb_ranks: np.ndarray | None = None


def adopted_signal(exprs: list[str], g: Grammar, ev: Evaluator, ops: Ops) -> np.ndarray:
    """채우기 신호들의 횡단면 순위 동일가중 평균 (하나면 그대로)."""
    sigs = [ev.evaluate(g.parse(e)) for e in exprs]
    if len(sigs) == 1:
        return sigs[0]
    ranks = np.stack([ops.rank(s.astype(np.float64)) for s in sigs])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # 모든 채우기가 결측인 칸
        return np.nanmean(ranks, axis=0).astype(np.float32)


def evaluate_adopted(exprs: list[str], g: Grammar, ev: Evaluator, data: EvalData, ops: Ops,
                     segments=SELECT_SEGMENTS, lags: int = 4, sign: int = 1) -> Adopted:
    sig = adopted_signal(exprs, g, ev, ops)
    if sign == -1:
        sig = -sig
    a = Adopted(exprs, sig)
    series = []
    for seg in segments:
        m, s = data.metrics(sig, seg, return_series=True)
        a.metrics[seg] = m
        if s is not None:
            series.append(s["excess_net"].to_numpy())
    if series:
        a.t_combined = nw_t(np.concatenate(series), lags)
    a.reb_ranks = np.vstack([data.signal_at_rebalances(sig, seg) for seg in segments])
    return a


def select_run(run_id: str, method: str, g: Grammar, ev: Evaluator, data: EvalData, protocol: dict,
               log=print, novelty=None) -> dict:
    """novelty: 프로토콜 v2의 FactorLibrary. 주면 부호 검사 뒤에 새로움 관문(잔차 t)을 적용한다."""
    sel_cfg, ctl = protocol["selection"], protocol["control"]
    trials = load_trials(run_id)
    tau, q, n_ctl = control_threshold(ctl["runs"], len(trials), ctl["quantile_cap"])
    cands = candidates_from_trials(trials).sort_values(["score", "first_trial"], ascending=[False, True])
    has_ff = bool((cands["kind"] == "freeform").any()) if len(cands) else False
    tau_ff = control_threshold(ctl["freeform_runs"], len(trials), ctl["quantile_cap"])[0] if has_ff else None
    n_ff_chosen = 0
    ops = Ops(g.numeric["min_periods_ratio"], g.numeric["min_cs_count"])
    records, chosen = [], []
    for _, c in cands.iterrows():
        rec = {k: c[k] for k in ("candidate_key", "kind", "template", "slots", "structure_key", "n_fills",
                                 "sign", "hypothesis")}
        rec["score"] = None if not np.isfinite(c["score"]) else float(c["score"])
        thr = tau_ff if c["kind"] == "freeform" else tau     # 자유 형식 후보는 자기 경로의 대조군 기준
        if not (np.isfinite(c["score"]) and c["score"] >= thr):
            continue                                   # 통과 기준 미달 후보는 기록하지 않는다 (시행 로그에 있다)
        use = [e for e, s in c["fills"] if s == s and s >= thr]
        a = evaluate_adopted(use, g, ev, data, ops, lags=data.cfg["nw_lags"], sign=c["sign"])
        rec.update({"candidate_id": candidate_id(use) + ("" if c["sign"] == 1 else "-neg"),
                    "ic_train": a.metrics["train"].get("ic_mean"), "ic_valid": a.metrics["valid"].get("ic_mean"), "adopted_exprs": use, "t_combined": a.t_combined,
                    "coverage_valid": a.metrics["valid"].get("coverage"),
                    "ir_net_train": a.metrics["train"].get("ir_net"), "ir_net_valid": a.metrics["valid"].get("ir_net")})
        if not (np.isfinite(a.t_combined) and a.t_combined >= sel_cfg["min_t"]):
            rec["status"] = "fail_t"
        elif (rec["coverage_valid"] or 0) < sel_cfg["min_coverage"]:
            rec["status"] = "fail_coverage"
        elif (sel_cfg.get("require_sign_agreement") and rec["hypothesis"] is not None
              and not rec["hypothesis"].get("post_hoc")          # 자유 형식(사후 가설)은 부호 일치 검사를 하지 않는다
              and not ((rec["ic_train"] or 0) > 0 and (rec["ic_valid"] or 0) > 0)):
            rec["status"] = "fail_sign"            # 가설의 기대 방향과 실제 방향이 다르다
        elif novelty is not None and not _novel(rec, a, novelty):
            rec["status"] = "fail_novelty"         # 알려진 팩터를 빼면 관문을 못 넘는다 (v2)
        else:
            corrs = [abs(signal_corr(a.reb_ranks, b.reb_ranks)) for b in chosen]
            rec["max_corr_selected"] = max(corrs) if corrs else None
            if corrs and max(corrs) >= sel_cfg["max_corr"]:
                rec["status"] = "dup_corr"
            elif len(chosen) >= sel_cfg["top_k"]:
                rec["status"] = "pass_not_top_k"
            elif c["kind"] == "freeform" and n_ff_chosen >= sel_cfg.get("freeform_max_selected", sel_cfg["top_k"]):
                rec["status"] = "freeform_cap"
            else:
                rec["status"] = "selected"
                chosen.append(a)
                n_ff_chosen += c["kind"] == "freeform"
        records.append(rec)
        log(f"  {rec['status']:15} 점수 {rec['score']:+.3f} t {a.t_combined:5.2f} | {c['template'] or use[0]}")
    out = {"protocol_version": protocol["version"], "run_id": run_id, "method": method,
           "n_trials": len(trials), "n_candidates": len(cands), "threshold": tau, "threshold_quantile": q,
           **({"threshold_freeform": tau_ff, "n_selected_freeform": n_ff_chosen} if has_ff else {}),
           "n_control_templates": n_ctl, "n_pass_score": len(records),
           "n_selected": sum(r["status"] == "selected" for r in records), "candidates": records,
           **({"novelty_version": novelty.cfg["version"]} if novelty is not None else {})}
    return out


def _novel(rec: dict, a: Adopted, novelty) -> bool:
    r = novelty.evaluate(a.signal)
    rec.update({"resid_t": r["t"], "resid_ir_net_train": r["ir_net_train"], "resid_ir_net_valid": r["ir_net_valid"]})
    return bool(np.isfinite(r["t"]) and r["t"] >= novelty.cfg["gate"]["min_t_resid"])


def freeze(selection: dict) -> dict:
    body = json.dumps(selection, ensure_ascii=False, sort_keys=True, default=_json_default)
    return {**selection, "sha256": hashlib.sha256(body.encode()).hexdigest()}


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    raise TypeError(type(o))
