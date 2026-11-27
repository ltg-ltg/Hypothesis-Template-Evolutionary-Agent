"""시행 로그: 모든 백테스트(슬롯 채우기 하나 = 1회)를 남긴다.

평가 예산 B와 시도 횟수 보정의 N은 이 로그로 센다. 파일: artifacts/trials/{run_id}.jsonl
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np

from ..config import ROOT

TRIALS_DIR = ROOT / "artifacts" / "trials"
SUMMARY_KEYS = ("n_reb", "coverage", "ic_mean", "ic_t", "ir_gross", "ir_net", "ir_net_t", "excess_net",
                "turnover", "pos_year_excess")


def _clean(v):
    if isinstance(v, (float, np.floating)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    return v


class TrialLog:
    def __init__(self, run_id: str, method: str, directory: Path | None = None):
        self.run_id, self.method = run_id, method
        self.path = (directory or TRIALS_DIR) / f"{run_id}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.n = sum(1 for _ in self.path.open(encoding="utf-8")) if self.path.exists() else 0

    def log(self, **rec) -> None:
        rec = {"at": datetime.now().isoformat(timespec="seconds"), "run_id": self.run_id,
               "method": self.method, "trial": self.n, **rec}
        for seg in ("train", "valid"):
            if seg in rec and isinstance(rec[seg], dict):
                rec[seg] = {k: rec[seg].get(k) for k in SUMMARY_KEYS}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(_clean(rec), ensure_ascii=False) + "\n")
        self.n += 1


def count_trials(directory: Path | None = None) -> int:
    """누적 평가 횟수 N (모든 실행)."""
    d = directory or TRIALS_DIR
    return sum(sum(1 for _ in p.open(encoding="utf-8")) for p in d.glob("*.jsonl")) if d.exists() else 0
