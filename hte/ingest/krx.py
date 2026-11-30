"""KRX Open API 클라이언트 ([1] 데이터 수집).

키는 프로젝트 루트 .env의 KRX_OPEN_API에서 읽는다. 요청 헤더 AUTH_KEY로 보낸다.
모든 서비스는 기준일(basDd) 하나를 받아 그날의 전 종목 단면을 돌려준다.
서비스마다 따로 이용 신청·승인이 필요하다. 승인되지 않은 서비스는 401을 준다.

이용 조건 (kr_surrogate_alpha_search docs/korea_study_design.md 5.0 요약): 키당 일 10,000회, 제3자 제공 금지, 출처 "KRX 통계정보" 표시.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

from .dart import BudgetExceeded, CallBudget  # noqa: F401  (BudgetExceeded는 호출자가 잡는다)

from .paths import ENV_FILE, RAW as RAW_ROOT
BASE_URL = "https://data-dbg.krx.co.kr/svc/apis"
DAILY_LIMIT = 9500          # 한도 10,000회에서 여유를 둔다

# 이름 → 경로
SERVICES = {
    "stk_trd": "sto/stk_bydd_trd",            # 유가증권 일별매매정보
    "ksq_trd": "sto/ksq_bydd_trd",            # 코스닥 일별매매정보
    "stk_info": "sto/stk_isu_base_info",      # 유가증권 종목기본정보
    "ksq_info": "sto/ksq_isu_base_info",      # 코스닥 종목기본정보
    "kospi_idx": "idx/kospi_dd_trd",          # KOSPI 시리즈 일별시세
    "kosdaq_idx": "idx/kosdaq_dd_trd",        # KOSDAQ 시리즈 일별시세
    "etf_trd": "etp/etf_bydd_trd",            # ETF 일별매매정보
}


class KrxError(RuntimeError):
    def __init__(self, service: str, http_status: int, body: str):
        super().__init__(f"KRX {service} HTTP {http_status}: {body[:200]}")
        self.service = service
        self.http_status = http_status


def krx_budget() -> CallBudget:
    return CallBudget(DAILY_LIMIT, RAW_ROOT / "krx" / "_call_budget.json")


class KrxClient:
    def __init__(self, api_key: str | None = None, pause: float = 0.2,
                 budget: CallBudget | None = None):
        load_dotenv(ENV_FILE)
        self.api_key = api_key or os.environ.get("KRX_OPEN_API")
        if not self.api_key:
            raise RuntimeError(".env에 KRX_OPEN_API가 없습니다")
        self.pause = pause
        self.budget = budget
        self.session = requests.Session()
        self.session.headers["AUTH_KEY"] = self.api_key.strip()
        self.n_calls = 0

    def fetch(self, service: str, bas_dd: str) -> list[dict]:
        """기준일(YYYYMMDD)의 전 종목 단면. 휴장일이면 빈 list."""
        path = SERVICES[service]
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                if self.budget is not None:
                    self.budget.spend()
                resp = self.session.get(f"{BASE_URL}/{path}", params={"basDd": bas_dd}, timeout=60)
                self.n_calls += 1
                time.sleep(self.pause)
                if resp.status_code != 200:
                    if resp.status_code >= 500 and attempt < 3:      # 서버 오류만 재시도
                        time.sleep(2 ** attempt)
                        continue
                    raise KrxError(service, resp.status_code, resp.text)
                return resp.json().get("OutBlock_1", [])
            except requests.RequestException as exc:
                last_exc = exc
                time.sleep(2 ** attempt)
        raise RuntimeError(f"KRX 요청 실패: {service} {bas_dd}") from last_exc
