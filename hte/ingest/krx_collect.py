"""KRX Open API 원본 수집: 거래일마다 7개 서비스의 전 종목 단면을 받아 그대로 저장한다.

    python -m hte.ingest.krx_collect            # 오늘 예산이 남는 만큼
    python -m hte.ingest.krx_collect --max-days 5

- 저장: data/raw/krx/{service}/{YYYY}/{YYYYMMDD}.json.gz (응답의 OutBlock_1 그대로). raw는 고치지 않는다.
- 휴장일: 평일마다 kospi_idx를 먼저 부른다. 비어 있으면 휴장일로 보고 _calendar.json에 적은 뒤 나머지를 건너뛴다.
  최근 3 평일 안의 빈 응답은 아직 안 올라온 것일 수 있어 휴장일로 적지 않는다.
  (2026-11-30 수정: 원본은 달력일 3일이라 금요일 자료가 주말을 지나 월요일 새벽에 휴장일로 잘못 적혔다. 2026-11-27)
- 순서: 2015-01-01 이후를 과거 → 최근 순으로 먼저 받고, 그다음 2010~2014년을 최근 → 과거 순으로 받는다.
- 이미 받은 파일은 다시 받지 않는다. 예산이 떨어지면 멈추고 다음 실행에서 이어받는다.
"""
from __future__ import annotations

import argparse
import gzip
import json
import logging
from datetime import date, timedelta

import numpy as np
import pandas as pd

from .krx import SERVICES, BudgetExceeded, KrxClient, krx_budget
from .paths import LOGS, RAW as RAW_ROOT

log = logging.getLogger("krx_collect")
RAW = RAW_ROOT / "krx"
CALENDAR = RAW / "_calendar.json"
FIRST_DATE = "2010-01-04"            # 제공 시작일 (2026-11-16 확인: 2009-12-30은 빈 응답)
PRIORITY_FROM = "2015-01-01"         # warmup_start. 이 뒤를 먼저 받는다
CALENDAR_SERVICE = "kospi_idx"
SETTLE_DAYS = 3                      # 평일 수


def raw_path(service: str, bas_dd: str):
    return RAW / service / bas_dd[:4] / f"{bas_dd}.json.gz"


def read_raw(service: str, bas_dd: str) -> list[dict]:
    with gzip.open(raw_path(service, bas_dd), "rt", encoding="utf-8") as fh:
        return json.load(fh)


def _write_raw(service: str, bas_dd: str, rows: list[dict]) -> None:
    path = raw_path(service, bas_dd)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump(rows, fh, ensure_ascii=False)
    tmp.replace(path)


def load_calendar() -> dict[str, bool]:
    """{YYYYMMDD: 거래일 여부}. 확인한 평일만 들어 있다."""
    return json.loads(CALENDAR.read_text(encoding="utf-8")) if CALENDAR.exists() else {}


def _save_calendar(cal: dict[str, bool]) -> None:
    CALENDAR.parent.mkdir(parents=True, exist_ok=True)
    tmp = CALENDAR.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(sorted(cal.items()))), encoding="utf-8")
    tmp.replace(CALENDAR)


def settle_day(today: date) -> str:
    """이 날 이하의 빈 응답만 휴장일로 확정한다: today에서 SETTLE_DAYS 평일 전."""
    return str(np.busday_offset(np.datetime64(today, "D"), -SETTLE_DAYS, roll="backward")).replace("-", "")


def target_days(today: date | None = None) -> list[str]:
    today = today or date.today()
    days = pd.bdate_range(FIRST_DATE, today - timedelta(days=1))
    recent = days[days >= PRIORITY_FROM]
    old = days[days < PRIORITY_FROM][::-1]
    return [d.strftime("%Y%m%d") for d in recent.append(old)]


def collect(client: KrxClient, *, max_days: int | None = None, today: date | None = None) -> dict:
    today = today or date.today()
    settle = settle_day(today)
    cal = load_calendar()
    stats = {"days_done": 0, "holidays": 0, "files": 0, "stopped": None}
    days = target_days(today)
    try:
        for bas_dd in days:
            if cal.get(bas_dd) is False:
                continue
            missing = [s for s in SERVICES if not raw_path(s, bas_dd).exists()]
            if not missing:
                cal.setdefault(bas_dd, True)   # 파일은 다 있는데 달력에 빠진 날을 메운다
                continue
            if max_days is not None and stats["days_done"] + stats["holidays"] >= max_days:
                stats["stopped"] = "max_days"
                break
            if CALENDAR_SERVICE in missing:
                rows = client.fetch(CALENDAR_SERVICE, bas_dd)
                if not rows:
                    if bas_dd <= settle:
                        cal[bas_dd] = False
                        stats["holidays"] += 1
                    continue
                _write_raw(CALENDAR_SERVICE, bas_dd, rows)
                stats["files"] += 1
                missing.remove(CALENDAR_SERVICE)
            cal[bas_dd] = True
            for service in missing:
                rows = client.fetch(service, bas_dd)
                if not rows and service != "etf_trd":
                    raise RuntimeError(f"거래일인데 {service} {bas_dd} 응답이 비어 있습니다")
                _write_raw(service, bas_dd, rows)
                stats["files"] += 1
            stats["days_done"] += 1
            if stats["days_done"] % 50 == 0:
                _save_calendar(cal)
                log.info("  %d일 완료 (마지막 %s), 남은 예산 %d", stats["days_done"], bas_dd,
                         client.budget.remaining if client.budget else -1)
    except BudgetExceeded:
        stats["stopped"] = "budget"
    finally:
        _save_calendar(cal)
        if client.budget is not None:
            client.budget.flush()
    trading = [d for d in days if cal.get(d)]
    complete = [d for d in trading if all(raw_path(s, d).exists() for s in SERVICES)]
    unknown = [d for d in days if d not in cal]
    stats.update(trading_days_known=len(trading), complete=len(complete), unchecked_weekdays=len(unknown))
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-days", type=int, default=None)
    args = parser.parse_args()
    log_dir = LOGS
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(log_dir / f"krx_collect_{date.today().isoformat()}.log",
                                                      encoding="utf-8")])
    from .runlock import LockHeld, ingest_lock
    try:
        with ingest_lock():
            client = KrxClient(budget=krx_budget())
            log.info("시작. 남은 예산 %d", client.budget.remaining)
            log.info("끝: %s", collect(client, max_days=args.max_days))
    except LockHeld as exc:
        log.info("%s. 종료", exc)


if __name__ == "__main__":
    main()
