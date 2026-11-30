"""구간과 테스트 접근 규칙.

탐색 모드(기본)에서는 계산 범위가 검증 구간 끝에서 멈춘다. 테스트 구간의 데이터는 신호 계산에도 쓰지 않는다.
테스트는 open_test(reason)로만 열고, 연 기록을 artifacts/test_access.jsonl에 남긴다.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from ..config import ROOT, load_yaml

TEST_LOG = ROOT / "artifacts" / "test_access.jsonl"
# 2026-11-30: 이동 구간 발굴(hte.run.discover)용. 이 환경변수에 yaml 경로를 주면 config/periods.yaml 대신 읽는다.
# 주지 않으면 기존과 같다 (실험 사다리·보고 재현에 영향 없음).
PERIODS_ENV = "HTE_PERIODS_FILE"
SEARCH_SEGMENTS = ("train", "valid")


@dataclass
class Periods:
    warmup_start: pd.Timestamp
    segments: dict[str, tuple[pd.Timestamp, pd.Timestamp | None]]
    gap_days: int

    @classmethod
    def load(cls) -> "Periods":
        import os
        path = os.environ.get(PERIODS_ENV)
        if path:
            import yaml
            raw = yaml.safe_load(open(path, encoding="utf-8"))
        else:
            raw = load_yaml("periods.yaml")
        segs = {k: (pd.Timestamp(v["start"]), pd.Timestamp(v["end"]) if v["end"] else None)
                for k, v in raw["segments"].items()}
        p = cls(pd.Timestamp(raw["warmup_start"]), segs, int(raw["gap_days"]))
        p.validate()
        return p

    def validate(self) -> None:
        order = ["train", "valid", "test"]
        prev_end = self.warmup_start
        for name in order:
            start, end = self.segments[name]
            if start <= prev_end:
                raise ValueError(f"구간 {name}의 시작 {start.date()}이 앞 구간 끝 {prev_end.date()}보다 앞선다")
            if end is not None and end < start:
                raise ValueError(f"구간 {name}의 끝이 시작보다 앞선다")
            prev_end = end if end is not None else start

    def end_of(self, name: str, panel_end: pd.Timestamp) -> pd.Timestamp:
        end = self.segments[name][1]
        return panel_end if end is None else min(end, panel_end)

    @property
    def search_end(self) -> pd.Timestamp:
        return self.segments["valid"][1]


def open_test(reason: str, candidates: list[str]) -> None:
    """테스트 구간을 연다. 보고할 후보 집합(alpha_id 목록)을 먼저 확정해 함께 기록한다."""
    if not reason or not candidates:
        raise ValueError("테스트를 열려면 사유와 확정된 후보 목록이 필요하다")
    TEST_LOG.parent.mkdir(parents=True, exist_ok=True)
    with TEST_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"opened_at": datetime.now().isoformat(timespec="seconds"), "reason": reason,
                             "n_candidates": len(candidates), "candidates": sorted(candidates)},
                            ensure_ascii=False) + "\n")
