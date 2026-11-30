"""OpenDART API 클라이언트 ([1] 데이터 수집).

키는 프로젝트 루트 .env의 OPEN_DART_API에서 읽는다.
"""
from __future__ import annotations

import io
import json
import os
import time
import zipfile
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

import requests
from dotenv import load_dotenv

from .paths import ENV_FILE, RAW as RAW_ROOT
BASE_URL = "https://opendart.fss.or.kr/api"

STATUS_OK = "000"
STATUS_NO_DATA = "013"
STATUS_RATE_LIMIT = "020"

# 보고서 코드
REPRT_Q1 = "11013"
REPRT_HALF = "11012"
REPRT_Q3 = "11014"
REPRT_ANNUAL = "11011"


class DartError(RuntimeError):
    def __init__(self, status: str, message: str):
        super().__init__(f"OpenDART status={status}: {message}")
        self.status = status


class BudgetExceeded(RuntimeError):
    """오늘 호출 예산을 다 썼다."""


class CallBudget:
    """일일 호출 수를 파일에 누적해서 여러 실행에 걸쳐 한도를 지킨다 (OpenDART 일 20,000회)."""

    def __init__(self, daily_limit: int = 19000, path: Path | None = None):
        self.daily_limit = daily_limit
        self.path = path or RAW_ROOT / "dart" / "_call_budget.json"
        self._since_flush = 0
        self._load()

    def _load(self) -> None:
        self.day = date.today().isoformat()
        self.used = 0
        if self.path.exists():
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            if saved.get("day") == self.day:
                self.used = int(saved.get("used", 0))

    def flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"day": self.day, "used": self.used}), encoding="utf-8")
        self._since_flush = 0

    @property
    def remaining(self) -> int:
        if date.today().isoformat() != self.day:
            self._load()
        return self.daily_limit - self.used

    def spend(self) -> None:
        if self.remaining <= 0:
            self.flush()
            raise BudgetExceeded(f"오늘({self.day}) 호출 예산 {self.daily_limit}회를 다 썼습니다")
        self.used += 1
        self._since_flush += 1
        if self._since_flush >= 25:
            self.flush()


class DartClient:
    def __init__(self, api_key: str | None = None, pause: float = 0.15,
                 budget: CallBudget | None = None):
        load_dotenv(ENV_FILE)
        self.api_key = api_key or os.environ.get("OPEN_DART_API")
        if not self.api_key:
            raise RuntimeError(".env에 OPEN_DART_API가 없습니다")
        self.pause = pause
        self.budget = budget
        self.session = requests.Session()
        self.n_calls = 0

    def _get(self, endpoint: str, params: dict) -> requests.Response:
        params = {"crtfc_key": self.api_key, **params}
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                if self.budget is not None:
                    self.budget.spend()
                resp = self.session.get(f"{BASE_URL}/{endpoint}", params=params, timeout=60)
                self.n_calls += 1
                resp.raise_for_status()
                time.sleep(self.pause)
                return resp
            except requests.RequestException as exc:  # 네트워크 오류만 재시도
                last_exc = exc
                time.sleep(2 ** attempt)
        raise RuntimeError(f"OpenDART 요청 실패: {endpoint}") from last_exc

    def get_json(self, endpoint: str, **params) -> dict:
        """status 000이면 본문, 013(데이터 없음)이면 빈 list를 담아 반환. 그 외는 예외."""
        data = self._get(f"{endpoint}.json", params).json()
        status = data.get("status")
        if status == STATUS_OK:
            return data
        if status == STATUS_NO_DATA:
            return {"status": status, "list": []}
        raise DartError(status, data.get("message", ""))

    def corp_codes(self) -> list[dict]:
        """고유번호 전체 목록 (corp_code, corp_name, stock_code, modify_date)."""
        resp = self._get("corpCode.xml", {})
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            xml_bytes = zf.read(zf.namelist()[0])
        root = ET.fromstring(xml_bytes)
        return [
            {child.tag: (child.text or "").strip() for child in item}
            for item in root.iter("list")
        ]

    def filings(self, corp_code: str, bgn_de: str, end_de: str, *,
                pblntf_ty: str = "A", last_reprt_at: str = "N") -> list[dict]:
        """공시 목록. last_reprt_at=N이면 정정 전 원본과 정정본이 모두 나온다."""
        out: list[dict] = []
        page = 1
        while True:
            data = self.get_json(
                "list", corp_code=corp_code, bgn_de=bgn_de, end_de=end_de,
                pblntf_ty=pblntf_ty, last_reprt_at=last_reprt_at,
                page_no=page, page_count=100,
            )
            out.extend(data.get("list", []))
            if page >= int(data.get("total_page", 1)):
                return out
            page += 1

    def company(self, corp_code: str) -> dict:
        """기업개황 (corp_cls: Y 유가, K 코스닥, N 코넥스, E 기타 / acc_mt 결산월 / induty_code)."""
        return self.get_json("company", corp_code=corp_code)

    def xbrl_zip(self, rcept_no: str) -> tuple[bytes | None, str]:
        """접수번호의 XBRL 원본 zip. 있으면 (bytes, 'OK'), 없으면 (None, status 코드).

        reprt_code는 결과에 영향을 주지 않는다 (2026-11-15 확인). 필수 인자라 고정값을 넣는다.
        """
        resp = self._get("fnlttXbrl.xml", {"rcept_no": rcept_no, "reprt_code": REPRT_ANNUAL})
        content = resp.content
        if content.startswith(b"PK"):
            return content, "OK"
        text = content[:500].decode("utf-8", "replace")
        start = text.find("<status>")
        return None, (text[start + 8:start + 11] if start >= 0 else "???")

    def xbrl_status(self, rcept_no: str, reprt_code: str) -> str:
        """XBRL 원본파일이 있으면 'OK', 없으면 OpenDART status 코드를 반환. 본문은 받지 않는다."""
        params = {"crtfc_key": self.api_key, "rcept_no": rcept_no, "reprt_code": reprt_code}
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                with self.session.get(f"{BASE_URL}/fnlttXbrl.xml", params=params,
                                      timeout=30, stream=True) as resp:
                    self.n_calls += 1
                    resp.raise_for_status()
                    head = next(resp.iter_content(1024), b"")
                time.sleep(self.pause)
                if head.startswith(b"PK"):
                    return "OK"
                text = head.decode("utf-8", "replace")
                start = text.find("<status>")
                return text[start + 8:start + 11] if start >= 0 else "???"
            except requests.RequestException as exc:
                last_exc = exc
                time.sleep(2 ** attempt)
        raise RuntimeError(f"OpenDART 요청 실패: fnlttXbrl {rcept_no}") from last_exc

    def financials(self, corp_code: str, bsns_year: int, reprt_code: str,
                   fs_div: str = "CFS") -> list[dict]:
        """단일회사 전체 재무제표 (fnlttSinglAcntAll)."""
        data = self.get_json(
            "fnlttSinglAcntAll", corp_code=corp_code, bsns_year=str(bsns_year),
            reprt_code=reprt_code, fs_div=fs_div,
        )
        return data.get("list", [])
