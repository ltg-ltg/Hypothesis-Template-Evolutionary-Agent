"""[1] OpenDART XBRL 원본파일 백필.

공시 목록(data/raw/dart/filings/)의 정기보고서 원본과 기재정정본마다 XBRL zip을 받아
data/raw/dart/xbrl/{corp_code}/{rcept_no}.zip에 저장한다.

- 받은 것과 "파일 없음"으로 확인된 것은 다시 요청하지 않는다 (_status.jsonl).
- 일일 호출 예산을 다 쓰면 멈추고, 다음 실행에서 이어받는다.

실행: python -m hte.ingest.dart_xbrl_backfill
"""
from __future__ import annotations

import json
import logging
import re

from .dart import BudgetExceeded, CallBudget, DartClient
from .dart_filings import FILINGS_DIR, RAW

log = logging.getLogger("dart_xbrl")
XBRL_DIR = RAW / "xbrl"
STATUS_LOG = XBRL_DIR / "_status.jsonl"
PERIODIC_RE = re.compile(r"^(?P<prefix>(\[[^\]]+\])*)(사업보고서|반기보고서|분기보고서)\s*\(\d{4}\.\d{2}\)")
NO_FILE = {"013", "014"}   # 데이터 없음 / 파일 없음: 다시 요청하지 않는다


def is_target(report_nm: str) -> bool:
    """정기보고서 원본과 기재정정본. 첨부정정·첨부추가는 본문 재무제표가 바뀌지 않으므로 제외."""
    m = PERIODIC_RE.match(report_nm.strip())
    if not m:
        return False
    prefix = m["prefix"]
    return prefix == "" or "기재정정" in prefix


def load_status() -> dict[str, str]:
    done: dict[str, str] = {}
    if STATUS_LOG.exists():
        with STATUS_LOG.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    done[rec["rcept_no"]] = rec["status"]
    return done


def work_list() -> list[dict]:
    items = []
    for path in sorted(FILINGS_DIR.glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        for f in doc["filings"]:
            if is_target(f["report_nm"]):
                items.append({"corp_code": doc["corp_code"], "rcept_no": f["rcept_no"]})
    return items


def backfill(client: DartClient) -> dict:
    XBRL_DIR.mkdir(parents=True, exist_ok=True)
    done = load_status()
    items = work_list()
    todo = [it for it in items if it["rcept_no"] not in done]
    stats = {"total": len(items), "already_done": len(items) - len(todo),
             "downloaded": 0, "no_file": 0, "other": 0, "remaining": len(todo), "stopped": None}
    log.info("XBRL 대상 %d건, 남은 것 %d건", len(items), len(todo))

    with STATUS_LOG.open("a", encoding="utf-8") as status_fh:
        for it in todo:
            try:
                content, status = client.xbrl_zip(it["rcept_no"])
            except BudgetExceeded as exc:
                stats["stopped"] = str(exc)
                break
            if status == "020":
                stats["stopped"] = "OpenDART 호출 한도 초과 (020)"
                break
            if content is not None:
                out_dir = XBRL_DIR / it["corp_code"]
                out_dir.mkdir(exist_ok=True)
                tmp = out_dir / f"{it['rcept_no']}.zip.tmp"
                tmp.write_bytes(content)
                tmp.replace(out_dir / f"{it['rcept_no']}.zip")
                stats["downloaded"] += 1
            elif status in NO_FILE:
                stats["no_file"] += 1
            else:
                stats["other"] += 1
                log.warning("예상 못 한 status %s: %s", status, it["rcept_no"])
                continue   # 기록하지 않고 다음 실행에서 다시 시도
            status_fh.write(json.dumps({"rcept_no": it["rcept_no"], "corp_code": it["corp_code"],
                                        "status": status}) + "\n")
            status_fh.flush()
            stats["remaining"] -= 1
            n = stats["downloaded"] + stats["no_file"]
            if n % 500 == 0:
                log.info("진행 %d건 (받음 %d, 파일 없음 %d), 남은 것 %d건",
                         n, stats["downloaded"], stats["no_file"], stats["remaining"])
    if client.budget:
        client.budget.flush()
    return stats


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    stats = backfill(DartClient(budget=CallBudget()))
    log.info("완료: %s", stats)


if __name__ == "__main__":
    main()
