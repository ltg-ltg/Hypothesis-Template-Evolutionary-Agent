"""원인 분석용 로더 (학습·검증 정보만, 테스트 구간은 쓰지 않는다)."""
from __future__ import annotations

import glob
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
METHODS = ["R", "A", "B_q", "B_d", "C_d", "D_d", "E_d", "G1_d", "G2_d", "G3_d", "H1_d", "H2_d", "H3_d"]
YEARS = {"train": 6.0, "valid": 2.0}


def run_ids(method: str) -> list[str]:
    return sorted(Path(f).stem for f in glob.glob(str(ART / "selections" / f"{method}_p1_s*.json")))


def selections(methods=METHODS) -> pd.DataFrame:
    """선택 단계까지 간 후보 (점수 통과) 전부, 방식·실행 열 포함."""
    rows = []
    for m in methods:
        for rid in run_ids(m):
            d = json.loads((ART / "selections" / f"{rid}.json").read_text(encoding="utf-8"))
            for c in d["candidates"]:
                rows.append({"method": m, "run_id": rid, "tau": d["threshold"], **c})
    return pd.DataFrame(rows)


def selection_meta(methods=METHODS) -> pd.DataFrame:
    rows = []
    for m in methods:
        for rid in run_ids(m):
            d = json.loads((ART / "selections" / f"{rid}.json").read_text(encoding="utf-8"))
            rows.append({"method": m, "run_id": rid, **{k: v for k, v in d.items() if k != "candidates"}})
    return pd.DataFrame(rows)


def trials(run_id: str) -> pd.DataFrame:
    return pd.read_json(ART / "trials" / f"{run_id}.jsonl", lines=True)


def all_trials(methods=METHODS) -> pd.DataFrame:
    out = []
    for m in methods:
        for rid in run_ids(m):
            t = trials(rid)
            t["method"], t["run_id"] = m, rid
            out.append(t)
    return pd.concat(out, ignore_index=True)


def templates(run_id: str) -> pd.DataFrame | None:
    p = ART / "runs" / run_id / "templates.parquet"
    return pd.read_parquet(p) if p.exists() else None


def score_of(ir_t, ir_v):
    return 0.5 * ir_t + 0.5 * ir_v - 0.5 * abs(ir_t - ir_v)      # = min(ir_t, ir_v) (eval.yaml 가중치에서)
