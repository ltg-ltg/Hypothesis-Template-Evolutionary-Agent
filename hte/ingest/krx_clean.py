"""KRX 원본 → 정제 테이블 ([1] 산출물). 값은 고치지 않고 형만 맞춘다 (원주가 그대로).

    python -m hte.ingest.krx_clean

연도별 파일로 쓴다 (pd.read_parquet(디렉터리)로 한 번에 읽는다). 원본 파일 수가 바뀐 연도만 다시 만든다.

- data/clean/prices/{YYYY}.parquet      date, ticker, name, market, sect, open, high, low, close, change, volume, value, mktcap, shares
- data/clean/share_info/{YYYY}.parquet  date, ticker, isin, name, name_full, list_date, market, secugrp, sect, stock_type, parval, shares
- data/clean/index_daily/{YYYY}.parquet date, family, name, close, open, high, low, volume, value, mktcap
- data/clean/etf_daily/{YYYY}.parquet   date, ticker, name, close, open, high, low, volume, value, mktcap, nav, shares, index_name

종목기본정보 응답에는 기준일이 없어서 파일 이름의 날짜를 붙인다. 무액면 주식의 parval은 NaN이다.
"""
from __future__ import annotations

import json
import logging

import pandas as pd

from .paths import CLEAN
from .krx_collect import RAW, read_raw

log = logging.getLogger("krx_clean")

LEDGER = CLEAN / "_krx_clean.json"
CLEAN_VERSION = 1

TRD_COLS = {"ISU_CD": "ticker", "ISU_NM": "name", "MKT_NM": "market", "SECT_TP_NM": "sect",
            "TDD_OPNPRC": "open", "TDD_HGPRC": "high", "TDD_LWPRC": "low", "TDD_CLSPRC": "close",
            "CMPPREVDD_PRC": "change",          # 기준가 대비. 기준가 = close − change (권리락·분할이 반영된 값)
            "ACC_TRDVOL": "volume", "ACC_TRDVAL": "value", "MKTCAP": "mktcap", "LIST_SHRS": "shares"}
INFO_COLS = {"ISU_SRT_CD": "ticker", "ISU_CD": "isin", "ISU_ABBRV": "name", "ISU_NM": "name_full",
             "LIST_DD": "list_date", "MKT_TP_NM": "market", "SECUGRP_NM": "secugrp", "SECT_TP_NM": "sect",
             "KIND_STKCERT_TP_NM": "stock_type", "PARVAL": "parval", "LIST_SHRS": "shares"}
IDX_COLS = {"IDX_CLSS": "family", "IDX_NM": "name", "CLSPRC_IDX": "close", "OPNPRC_IDX": "open",
            "HGPRC_IDX": "high", "LWPRC_IDX": "low", "ACC_TRDVOL": "volume", "ACC_TRDVAL": "value",
            "MKTCAP": "mktcap"}
ETF_COLS = {"ISU_CD": "ticker", "ISU_NM": "name", "TDD_CLSPRC": "close", "TDD_OPNPRC": "open",
            "TDD_HGPRC": "high", "TDD_LWPRC": "low", "ACC_TRDVOL": "volume", "ACC_TRDVAL": "value",
            "MKTCAP": "mktcap", "NAV": "nav", "LIST_SHRS": "shares", "IDX_IND_NM": "index_name"}
TEXT = {"ticker", "isin", "name", "name_full", "market", "secugrp", "sect", "stock_type", "family", "index_name"}

# 테이블 → (서비스들, 열 매핑, 키)
TABLES = {
    "prices": (("stk_trd", "ksq_trd"), TRD_COLS, ["date", "ticker"]),
    "share_info": (("stk_info", "ksq_info"), INFO_COLS, ["date", "ticker"]),
    "index_daily": (("kospi_idx", "kosdaq_idx"), IDX_COLS, ["date", "family", "name"]),
    "etf_daily": (("etf_trd",), ETF_COLS, ["date", "ticker"]),
}


def to_frame(rows: list[dict], cols: dict[str, str], bas_dd: str) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=list(cols)).rename(columns=cols)
    for col in df.columns:
        if col in TEXT:
            df[col] = df[col].astype("string").str.strip()
        elif col == "list_date":
            df[col] = pd.to_datetime(df[col], format="%Y%m%d", errors="coerce")
        else:
            df[col] = pd.to_numeric(df[col].astype("string").str.replace(",", "", regex=False), errors="coerce")
    df.insert(0, "date", pd.Timestamp(bas_dd))
    return df


def _year_files(service: str, year: str) -> list[str]:
    folder = RAW / service / year
    return sorted(p.name[:8] for p in folder.glob("*.json.gz")) if folder.exists() else []


def build_year(table: str, year: str) -> pd.DataFrame:
    services, cols, key = TABLES[table]
    frames = [to_frame(read_raw(s, d), cols, d) for s in services for d in _year_files(s, year)]
    frames = [f for f in frames if len(f)]
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True).sort_values(key, kind="stable").reset_index(drop=True)
    dup = df.duplicated(key).sum()
    if dup:
        raise RuntimeError(f"{table} {year}: 키 중복 {dup}행")
    return df


def build_all(force: bool = False) -> dict:
    ledger = json.loads(LEDGER.read_text(encoding="utf-8")) if LEDGER.exists() else {}
    if ledger.get("version") != CLEAN_VERSION:
        ledger = {"version": CLEAN_VERSION, "years": {}}
    stats = {"rebuilt": 0, "rows": {}}
    for table, (services, _, _) in TABLES.items():
        years = sorted({p.name for s in services if (RAW / s).exists() for p in (RAW / s).iterdir() if p.is_dir()})
        for year in years:
            n_files = sum(len(_year_files(s, year)) for s in services)
            tag = f"{table}/{year}"
            out = CLEAN / table / f"{year}.parquet"
            if not force and ledger["years"].get(tag) == n_files and out.exists():
                continue
            df = build_year(table, year)
            if df.empty:
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(out, index=False)
            ledger["years"][tag] = n_files
            stats["rebuilt"] += 1
            stats["rows"][tag] = len(df)
    LEDGER.write_text(json.dumps(ledger), encoding="utf-8")
    return stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    print(build_all())
