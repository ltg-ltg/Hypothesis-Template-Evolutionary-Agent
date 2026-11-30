"""[1] OpenDART 정기공시 목록 수집.

종목코드가 있는 모든 회사의 정기보고서 목록(원본 + 모든 정정본)을 받아
data/raw/dart/filings/{corp_code}.json에 저장한다.

- 다시 받을 때는 접수번호 기준으로 합치고, 처음 본 날짜(first_seen)를 유지한다.
- 중단돼도 이어받는다. refresh_days 안에 받은 회사는 건너뛴다.

실행: python -m hte.ingest.dart_filings [--refresh-days 30]
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import date, datetime

from .dart import BudgetExceeded, CallBudget, DartClient, DartError
from .paths import RAW as RAW_ROOT

log = logging.getLogger("dart_filings")
RAW = RAW_ROOT / "dart"
FILINGS_DIR = RAW / "filings"
START_DATE = "20150101"   # 2016년 TTM·증가율에 2015년 분기 보고서가 필요하다


def write_json(path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def collect(client: DartClient, refresh_days: int = 30) -> dict:
    FILINGS_DIR.mkdir(parents=True, exist_ok=True)
    today = date.today().isoformat()

    corps = [c for c in client.corp_codes() if c["stock_code"]]
    write_json(RAW / f"corp_codes_{today}.json", corps)

    stats = {"corps": len(corps), "fetched": 0, "skipped": 0, "new_filings": 0, "stopped": None}
    for corp in corps:
        path = FILINGS_DIR / f"{corp['corp_code']}.json"
        saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        if saved:
            age = (date.today() - datetime.fromisoformat(saved["fetched_at"]).date()).days
            if age < refresh_days and saved.get("start_date") == START_DATE:
                stats["skipped"] += 1
                continue
        try:
            rows = client.filings(corp["corp_code"], START_DATE, today.replace("-", ""))
        except BudgetExceeded as exc:
            stats["stopped"] = str(exc)
            break
        except DartError as exc:
            if exc.status == "020":
                stats["stopped"] = str(exc)
                break
            raise
        known = {f["rcept_no"]: f for f in (saved["filings"] if saved else [])}
        for row in rows:
            if row["rcept_no"] not in known:
                row["first_seen"] = today
                known[row["rcept_no"]] = row
                stats["new_filings"] += 1
        write_json(path, {
            "corp_code": corp["corp_code"], "stock_code": corp["stock_code"],
            "corp_name": corp["corp_name"], "fetched_at": today, "start_date": START_DATE,
            "filings": sorted(known.values(), key=lambda f: f["rcept_no"]),
        })
        stats["fetched"] += 1
        if stats["fetched"] % 200 == 0:
            log.info("공시 목록 %d개사 수집 (신규 공시 %d건)", stats["fetched"], stats["new_filings"])
    if client.budget:
        client.budget.flush()
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh-days", type=int, default=30)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    stats = collect(DartClient(budget=CallBudget()), args.refresh_days)
    log.info("완료: %s", stats)


if __name__ == "__main__":
    main()
