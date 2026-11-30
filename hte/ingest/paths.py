"""수집기 경로. 모든 데이터는 config/data.yaml의 data_root 아래에 둔다.

    {data_root}/raw/krx, raw/dart   API 원본 (고치지 않는다)
    {data_root}/clean               정제 테이블 (hte.data.build의 입력)
    {data_root}/fields              재무 필드 이벤트
    {data_root}/logs                수집 로그

API 키는 저장소 루트 .env (KRX_OPEN_API, OPEN_DART_API).
2026-11-30: kr_quant_machine의 수집기(src/ingest, src/fields/fundamental.py)를 옮겨 왔다. 원본 프로젝트는 중단.
"""
from __future__ import annotations

from pathlib import Path

from ..config import CONFIG_DIR, ROOT, data_config

DATA_ROOT = Path(data_config()["data_root"])
RAW = DATA_ROOT / "raw"
CLEAN = DATA_ROOT / "clean"
FIELDS = DATA_ROOT / "fields"
LOGS = DATA_ROOT / "logs"
ENV_FILE = ROOT / ".env"
ACCOUNTS_YAML = CONFIG_DIR / "accounts.yaml"
