"""[1] OpenDART XBRL 원본 → 사실(fact) 테이블.

data/raw/dart/xbrl/{corp_code}/{rcept_no}.zip을 읽어 회사별로
data/clean/dart_facts/{corp_code}.parquet에 저장한다. 접수번호 단위라 시점 기준(PIT)이 유지된다.

한 행 = 한 공시의 한 수치:
    corp_code, stock_code, rcept_no, rcept_dt, report_nm,
    fs_div (CFS 연결 / OFS 별도), concept, label_ko,
    period_start (시점 값이면 없음), period_end, unit, decimals, value, ctx

- 재무제표 본문 줄만 담는다: 연결/별도 축 하나만 가진 수치. 자본변동표의 자본 구성요소별 값과
  주석의 세부 분해(다른 축이 붙은 값)는 제외한다.
- concept은 "ifrs-full:Revenue", "dart:OperatingIncomeLoss", "entity:udf_..." 꼴이다.
  옛 택소노미의 ifrs 접두어는 ifrs-full로 통일한다. entity는 회사가 직접 만든 계정이다.
- 기간은 context의 실제 날짜를 쓴다. 누적/분기 구분과 표준 계정 매핑은 다음 단계에서 한다.
- 새 zip이 생긴 회사만 다시 만든다 (_parsed.json).

실행: python -m hte.ingest.dart_xbrl_parse [--workers 6] [--force]
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import zipfile
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from .paths import CLEAN
from .dart_filings import FILINGS_DIR, RAW

log = logging.getLogger("dart_xbrl_parse")
XBRL_DIR = RAW / "xbrl"
OUT_DIR = CLEAN / "dart_facts"
LEDGER = OUT_DIR / "_parsed.json"
PARSER_VERSION = 1   # 올리면 전부 다시 만든다

XI = "{http://www.xbrl.org/2003/instance}"
XD = "{http://xbrl.org/2006/xbrldi}"
LINK = "{http://www.xbrl.org/2003/linkbase}"
XLINK = "{http://www.w3.org/1999/xlink}"
NIL = "{http://www.w3.org/2001/XMLSchema-instance}nil"
CS_AXIS = "ConsolidatedAndSeparateFinancialStatementsAxis"
STD_LABEL = "http://www.xbrl.org/2003/role/label"

COLUMNS = ["corp_code", "stock_code", "rcept_no", "rcept_dt", "report_nm", "fs_div", "concept",
           "label_ko", "period_start", "period_end", "unit", "decimals", "value", "ctx"]


def ns_kind(ns: str) -> str:
    """네임스페이스 URI → ifrs-full / dart / dart-gcd / entity."""
    if "/entity" in ns:
        return "entity"
    last = ns.rstrip("/").split("/")[-1]
    return "ifrs-full" if last == "ifrs" else last


def read_labels(zf: zipfile.ZipFile) -> dict[str, str]:
    """한글 라벨 linkbase → {"접두어_요소이름": 라벨}. 표준 라벨을 우선한다."""
    names = [n for n in zf.namelist() if n.endswith(".xml") and "lab" in n.rsplit("/", 1)[-1]
             and "ko" in n.rsplit("/", 1)[-1]]
    out: dict[str, str] = {}
    for name in names:
        try:
            root = ET.parse(io.BytesIO(zf.read(name))).getroot()
        except ET.ParseError:
            continue
        for link in root.iter(LINK + "labelLink"):
            locs = {loc.get(XLINK + "label"): loc.get(XLINK + "href", "").rsplit("#", 1)[-1]
                    for loc in link.iter(LINK + "loc")}
            texts: dict[str, tuple[bool, str]] = {}
            for lab in link.iter(LINK + "label"):
                key = lab.get(XLINK + "label")
                is_std = lab.get(XLINK + "role") == STD_LABEL
                if key not in texts or (is_std and not texts[key][0]):
                    texts[key] = (is_std, (lab.text or "").strip())
            for arc in link.iter(LINK + "labelArc"):
                frag = locs.get(arc.get(XLINK + "from"))
                lab = texts.get(arc.get(XLINK + "to"))
                if frag and lab and (frag not in out or lab[0]):
                    out[frag] = lab[1]
    return out


def parse_zip(path: Path) -> list[tuple]:
    """zip 하나 → (fs_div, concept, label_ko, period_start, period_end, unit, decimals, value, ctx) 목록."""
    with zipfile.ZipFile(path) as zf:
        inst = [n for n in zf.namelist() if n.endswith(".xbrl")]
        if not inst:
            raise ValueError("xbrl 인스턴스 파일 없음")
        root = ET.parse(io.BytesIO(zf.read(inst[0]))).getroot()
        labels = read_labels(zf)

    contexts: dict[str, tuple] = {}
    for c in root.iter(XI + "context"):
        members = list(c.iter(XD + "explicitMember"))
        if len(members) != 1 or any(True for _ in c.iter(XD + "typedMember")):
            continue   # 본문 줄이 아님
        if members[0].get("dimension", "").split(":")[-1] != CS_AXIS:
            continue
        member = (members[0].text or "").split(":")[-1].strip()
        fs_div = {"ConsolidatedMember": "CFS", "SeparateMember": "OFS"}.get(member)
        if fs_div is None:
            continue
        start = c.findtext(f"{XI}period/{XI}startDate")
        end = c.findtext(f"{XI}period/{XI}endDate") or c.findtext(f"{XI}period/{XI}instant")
        if not end:
            continue
        contexts[c.get("id")] = (fs_div, start.strip() if start else None, end.strip(),
                                 c.get("id").split("_", 1)[0])

    rows = []
    for el in root:
        ctx = contexts.get(el.get("contextRef"))
        unit = el.get("unitRef")
        if ctx is None or unit is None or el.get(NIL) == "true":
            continue
        text = (el.text or "").strip()
        if not text:
            continue
        try:
            value = float(text)
        except ValueError:
            continue
        ns, local = el.tag[1:].split("}")
        kind = ns_kind(ns)
        prefix_guess = ("ifrs-full_", "ifrs_") if kind == "ifrs-full" else (f"{kind}_",)
        label = None
        if kind == "entity":
            label = next((v for k, v in labels.items() if k.endswith("_" + local)), None)
        else:
            for p in prefix_guess:
                label = labels.get(p + local)
                if label is not None:
                    break
        rows.append((ctx[0], f"{kind}:{local}", label, ctx[1], ctx[2], unit,
                     el.get("decimals"), value, ctx[3]))
    return rows


def parse_corp(corp_code: str) -> dict:
    """회사 하나의 zip 전부 → parquet. 결과 요약을 돌려준다."""
    corp_dir = XBRL_DIR / corp_code
    filings_path = FILINGS_DIR / f"{corp_code}.json"
    meta = json.loads(filings_path.read_text(encoding="utf-8")) if filings_path.exists() else {}
    by_rcept = {f["rcept_no"]: f for f in meta.get("filings", [])}
    stock_code = meta.get("stock_code")

    records, parsed, failed = [], [], []
    for path in sorted(corp_dir.glob("*.zip")):
        rcept_no = path.stem
        try:
            rows = parse_zip(path)
        except Exception as exc:   # 깨진 zip·XML은 건너뛰고 기록한다
            failed.append({"rcept_no": rcept_no, "error": repr(exc)[:200]})
            continue
        filing = by_rcept.get(rcept_no, {})
        head = (corp_code, stock_code, rcept_no, filing.get("rcept_dt"), filing.get("report_nm"))
        records.extend(head + r for r in rows)
        parsed.append(rcept_no)

    df = pd.DataFrame.from_records(records, columns=COLUMNS)
    for col in ("rcept_dt", "period_start", "period_end"):
        df[col] = pd.to_datetime(df[col], errors="coerce").dt.date
    for col in ("fs_div", "concept", "label_ko", "unit", "decimals", "ctx", "report_nm"):
        df[col] = df[col].astype("category")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{corp_code}.parquet"
    tmp = out.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(out)
    return {"corp_code": corp_code, "parsed": parsed, "failed": failed, "rows": len(df)}


def load_ledger() -> dict:
    if LEDGER.exists():
        led = json.loads(LEDGER.read_text(encoding="utf-8"))
        if led.get("version") == PARSER_VERSION:
            return led
    return {"version": PARSER_VERSION, "corps": {}}


def parse_all(workers: int = 6, force: bool = False) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ledger = {"version": PARSER_VERSION, "corps": {}} if force else load_ledger()
    todo = []
    for corp_dir in sorted(p for p in XBRL_DIR.iterdir() if p.is_dir()):
        have = sorted(p.stem for p in corp_dir.glob("*.zip"))
        seen = ledger["corps"].get(corp_dir.name)
        if have and (seen is None or seen["zips"] != have):
            todo.append(corp_dir.name)
    stats = {"corps_todo": len(todo), "filings": 0, "rows": 0, "failed": 0}
    log.info("파싱 대상 %d개사", len(todo))

    def record(res: dict) -> None:
        have = sorted(p.stem for p in (XBRL_DIR / res["corp_code"]).glob("*.zip"))
        ledger["corps"][res["corp_code"]] = {"zips": have, "failed": res["failed"], "rows": res["rows"]}
        stats["filings"] += len(res["parsed"])
        stats["rows"] += res["rows"]
        stats["failed"] += len(res["failed"])
        for f in res["failed"]:
            log.warning("파싱 실패 %s %s: %s", res["corp_code"], f["rcept_no"], f["error"])

    def save() -> None:
        tmp = LEDGER.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(ledger), encoding="utf-8")
        tmp.replace(LEDGER)

    if workers <= 1:
        results = map(parse_corp, todo)
    else:
        pool = ProcessPoolExecutor(max_workers=workers)
        results = pool.map(parse_corp, todo, chunksize=4)
    for i, res in enumerate(results, 1):
        record(res)
        if i % 100 == 0:
            save()
            log.info("파싱 %d/%d개사 (공시 %d건, %d행)", i, len(todo), stats["filings"], stats["rows"])
    save()
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    log.info("완료: %s", parse_all(args.workers, args.force))


if __name__ == "__main__":
    main()
