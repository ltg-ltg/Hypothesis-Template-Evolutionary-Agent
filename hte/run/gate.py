"""2단계 수율 게이트 판정 (docs/roadmap.md 2단계, 2026-11-30 등록).

    python -m hte.run.gate --name {이름}      # artifacts/gate/{이름}/*.json (새 구성 선택 파일) vs 기준선 V2B_d 20개

판정: 새 구성 − 기준선의 실행당 선택 수 평균 차이, Welch 단측 95% 하한 > −0.7개면 통과.
보조(보고만): 선택 0개 실행 비율, 실행당 LLM 비용·시간, 템플릿 처음부터 유효율.
"""
from __future__ import annotations

import argparse
import json
from statistics import NormalDist

import numpy as np

from ..config import ROOT

MARGIN = -0.7
ALPHA = 0.05
MIN_RUNS = 20
GATE_DIR = ROOT / "artifacts" / "gate"


def t_quantile(p: float, df: float) -> float:
    """t 분포 분위수의 Cornish–Fisher 근사 (자유도 10 이상에서 오차 약 0.001 이하)."""
    z = NormalDist().inv_cdf(p)
    return (z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2)
            + (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / (384 * df ** 3))


def welch_lower(new: np.ndarray, base: np.ndarray, alpha: float = ALPHA) -> dict:
    new, base = np.asarray(new, float), np.asarray(base, float)
    va, vb = new.var(ddof=1) / len(new), base.var(ddof=1) / len(base)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(new) - 1) + vb ** 2 / (len(base) - 1)) if se > 0 else float("inf")
    diff = float(new.mean() - base.mean())
    tq = t_quantile(1 - alpha, df) if np.isfinite(df) else NormalDist().inv_cdf(1 - alpha)
    return {"diff": diff, "se": float(se), "df": float(df), "t_quantile": float(tq), "lower": float(diff - tq * se)}


def verdict(res: dict, n_new: int, margin: float = MARGIN) -> str:
    if n_new < MIN_RUNS:
        return f"판정 불가: 새 구성 실행 {n_new}개 < {MIN_RUNS}"
    return "통과" if res["lower"] > margin else "탈락"


def run_extras(run_ids: list[str]) -> dict:
    cost, secs, vf, req = [], [], 0, 0
    for r in run_ids:
        p = ROOT / "artifacts" / "runs" / r / "summary.json"
        if not p.exists():
            continue
        s = json.loads(p.read_text(encoding="utf-8"))
        cost.append((s.get("llm") or {}).get("cost") or np.nan)
        secs.append(s.get("seconds_total") or np.nan)
        gb = s.get("gen_b") or {}
        vf += gb.get("valid_first", 0)
        req += gb.get("returned", 0)
    return {"mean_llm_cost_usd": float(np.nanmean(cost)) if cost else None,
            "mean_seconds": float(np.nanmean(secs)) if secs else None,
            "template_valid_first_rate": vf / req if req else None}


def main() -> None:
    from .infer import load_selections
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    base_sels = load_selections()                          # 해시 매니페스트 확인
    base = np.array([s["n_selected"] for s in base_sels])
    new_sels = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((GATE_DIR / args.name).glob("*.json"))]
    if any(s.get("protocol_version") != 2 for s in new_sels):
        raise SystemExit("새 구성 선택 파일은 protocol_v2 규칙이어야 한다")
    new = np.array([s["n_selected"] for s in new_sels])
    res = welch_lower(new, base) if len(new) >= 2 else {}
    out = {"name": args.name, "n_new": int(len(new)), "n_base": int(len(base)),
           "mean_new": float(new.mean()) if len(new) else None, "mean_base": float(base.mean()),
           "margin": MARGIN, **res, "verdict": verdict(res, len(new)) if res else "판정 불가",
           "zero_rate_new": float((new == 0).mean()) if len(new) else None, "zero_rate_base": float((base == 0).mean()),
           "new": run_extras([s["run_id"] for s in new_sels]),
           "base": run_extras([s["run_id"] for s in base_sels])}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (GATE_DIR / args.name / "verdict.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
