"""일일 수집: KRX 수집·정제·수정계수 → OpenDART 공시 목록 → XBRL 백필 → XBRL 파싱 → 재무 패널 → 재무 필드 이벤트.

작업 스케줄러가 하루 한 번 실행한다. 로그는 {data_root}/logs/daily_{날짜}.log.
다른 수집 작업(krx_collect 단독 실행 포함)이 돌고 있으면 바로 끝낸다 (runlock).

실행: python -m hte.ingest.daily
"""
from __future__ import annotations

import logging
import sys
from datetime import date

from .fund_events import build_events
from .dart import CallBudget, DartClient
from .dart_filings import RAW, collect
from .dart_fundamentals import build_all
from .dart_xbrl_backfill import backfill
from .dart_xbrl_parse import parse_all
from .paths import LOGS
from .runlock import LockHeld, ingest_lock


def run_krx(log) -> None:
    """KRX 수집 → 정제 → 수정계수. 실패해도 OpenDART 쪽은 계속한다."""
    try:
        from . import krx_adjust, krx_clean
        from .krx import KrxClient, krx_budget
        from .krx_collect import collect as krx_collect
        client = KrxClient(budget=krx_budget())
        log.info("KRX 수집: %s", krx_collect(client))
        log.info("KRX 정제: %s", krx_clean.build_all())
        events, factors = krx_adjust.build()
        log.info("KRX 수정계수: 이벤트 %d건, 계수 %d행", len(events), len(factors))
    except Exception:
        log.exception("KRX 단계 실패")


def main() -> int:
    log_dir = LOGS
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s %(message)s",
        handlers=[logging.FileHandler(log_dir / f"daily_{date.today().isoformat()}.log",
                                      encoding="utf-8")],
    )
    log = logging.getLogger("dart_daily")
    RAW.mkdir(parents=True, exist_ok=True)
    try:
        with ingest_lock():
            return _run(log)
    except LockHeld as exc:
        log.info("%s. 종료", exc)
        return 0


def _run(log) -> int:
    try:
        run_krx(log)
        budget = CallBudget()
        client = DartClient(budget=budget)
        log.info("시작. 오늘 남은 호출 예산 %d", budget.remaining)
        log.info("공시 목록: %s", collect(client, refresh_days=30))
        log.info("XBRL 백필: %s", backfill(client))
        log.info("XBRL 파싱: %s", parse_all())
        log.info("재무 패널: %s", build_all())
        log.info("재무 필드 이벤트: %d행", len(build_events()))
        log.info("끝. 오늘 사용 %d회", budget.used)
        return 0
    except Exception:
        log.exception("실패")
        return 1


if __name__ == "__main__":
    sys.exit(main())
