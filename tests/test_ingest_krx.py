"""KRX 정제·수정계수: 형 변환, 기준가로 찾는 이벤트, 앞에서부터 누적하는 계수."""
import pandas as pd
import pytest

from hte.ingest.krx_adjust import build
from hte.ingest.krx_clean import INFO_COLS, TRD_COLS, to_frame
from hte.ingest.krx_collect import target_days


def trd(code, close, change, open_=None, vol=100):
    return {"BAS_DD": "x", "ISU_CD": code, "ISU_NM": f"N{code}", "MKT_NM": "KOSPI", "SECT_TP_NM": "",
            "TDD_CLSPRC": str(close), "CMPPREVDD_PRC": str(change), "FLUC_RT": "0",
            "TDD_OPNPRC": str(open_ if open_ is not None else close), "TDD_HGPRC": str(close),
            "TDD_LWPRC": str(close), "ACC_TRDVOL": str(vol), "ACC_TRDVAL": "1,000", "MKTCAP": "1", "LIST_SHRS": "10"}


def info(code, parval, shares):
    return {"ISU_CD": f"KR7{code}000", "ISU_SRT_CD": code, "ISU_NM": "n", "ISU_ABBRV": "n", "ISU_ENG_NM": "n",
            "LIST_DD": "20000104", "MKT_TP_NM": "KOSPI", "SECUGRP_NM": "주권", "SECT_TP_NM": "",
            "KIND_STKCERT_TP_NM": "보통주", "PARVAL": parval, "LIST_SHRS": str(shares)}


def test_to_frame_types():
    df = to_frame([trd("005930", 2650000, 0)], TRD_COLS, "20180503")
    assert df.loc[0, "date"] == pd.Timestamp("2018-05-03") and df.loc[0, "ticker"] == "005930"
    assert df.loc[0, "close"] == 2650000 and df.loc[0, "value"] == 1000      # 쉼표 제거
    inf = to_frame([info("005930", "무액면", 5)], INFO_COLS, "20180503")
    assert pd.isna(inf.loc[0, "parval"]) and inf.loc[0, "list_date"] == pd.Timestamp("2000-01-04")


def test_adj_factor_from_base_price():
    days = ["20180502", "20180503", "20180504", "20180508"]
    # A: 50대 1 분할 (전일 2,650,000 → 기준가 53,000). B: 이벤트 없음. C: 10대 1 병합 뒤 재개
    rows = {
        "20180502": [trd("A", 2600000, 10000), trd("B", 1000, 10), trd("C", 500, 0)],
        "20180503": [trd("A", 2650000, 50000), trd("B", 1010, 10), trd("C", 500, 0, open_=0, vol=0)],
        "20180504": [trd("A", 51900, -1100), trd("B", 990, -20), trd("C", 5500, 500)],
        "20180508": [trd("A", 52600, 700), trd("B", 1000, 10), trd("C", 5400, -100)],
    }
    infos = {
        "20180502": [info("A", "5000", 100), info("B", "500", 10), info("C", "500", 1000)],
        "20180503": [info("A", "5000", 100), info("B", "500", 10), info("C", "500", 1000)],
        "20180504": [info("A", "100", 5000), info("B", "500", 10), info("C", "5000", 100)],
        "20180508": [info("A", "100", 5000), info("B", "500", 10), info("C", "5000", 100)],
    }
    prices = pd.concat([to_frame(rows[d], TRD_COLS, d) for d in days], ignore_index=True)
    share_info = pd.concat([to_frame(infos[d], INFO_COLS, d) for d in days], ignore_index=True)
    events, factors = build(prices, share_info, write=False)

    assert list(events["ticker"]) == ["A", "C"] and (events["date"] == pd.Timestamp("2018-05-04")).all()
    a, c = events.iloc[0], events.iloc[1]
    assert a["ratio"] == pytest.approx(50.0) and a["kind"] == "split" and a["shares"] == 5000
    assert c["ratio"] == pytest.approx(0.1) and c["kind"] == "reverse_split"

    f = factors.pivot(index="date", columns="ticker", values="adj_factor")
    assert list(f["A"]) == pytest.approx([1, 1, 50, 50]) and (f["B"] == 1).all()
    close = prices.pivot(index="date", columns="ticker", values="close").astype(float)
    ret = (close * f).pct_change().loc["2018-05-04"]
    assert ret["A"] == pytest.approx(51900 / 53000 - 1)          # 종가 / 기준가 − 1
    assert ret["C"] == pytest.approx(5500 / 5000 - 1)
    assert ret["B"] == pytest.approx(990 / 1010 - 1)


def test_target_days_order():
    from datetime import date
    days = target_days(date(2026, 11, 16))
    assert days[0] == "20150101" and days[-1] == "20100104" and "20261113" in days and "20261116" not in days
    assert len(days) == len(set(days)) and days.index("20261113") < days.index("20141231")


class _FakeClient:
    budget = None

    def __init__(self):
        self.calls = []

    def fetch(self, service, bas_dd):
        self.calls.append((service, bas_dd))
        return [{"x": 1}]


def _patch_raw(monkeypatch, tmp_path):
    from hte.ingest import krx_collect as kc
    monkeypatch.setattr(kc, "RAW", tmp_path)
    monkeypatch.setattr(kc, "CALENDAR", tmp_path / "_calendar.json")
    return kc


def test_collect_fills_calendar_for_days_with_all_files(monkeypatch, tmp_path):
    """원본 파일은 다 있는데 달력에 빠진 날은 API 호출 없이 거래일로 채운다."""
    from datetime import date
    kc = _patch_raw(monkeypatch, tmp_path)
    monkeypatch.setattr(kc, "target_days", lambda today=None: ["20170112", "20170113"])
    for s in kc.SERVICES:
        kc._write_raw(s, "20170112", [{"x": 1}])
    kc._save_calendar({"20170113": True})
    for s in kc.SERVICES:
        kc._write_raw(s, "20170113", [{"x": 1}])
    client = _FakeClient()
    stats = kc.collect(client, today=date(2026, 11, 19))
    assert client.calls == []
    assert kc.load_calendar() == {"20170112": True, "20170113": True}
    assert stats["unchecked_weekdays"] == 0
    assert stats["complete"] == 2


def test_ingest_lock_blocks_live_and_takes_stale(tmp_path, monkeypatch):
    import os
    from hte.ingest import runlock
    lock = tmp_path / "_ingest.lock"
    with runlock.ingest_lock(lock):
        assert lock.read_text() == str(os.getpid())
        monkeypatch.setattr(runlock.os, "getpid", lambda: -999)   # 다른 프로세스인 척
        with pytest.raises(runlock.LockHeld):
            with runlock.ingest_lock(lock):
                pass
        monkeypatch.undo()
    assert not lock.exists()
    lock.write_text("999999")                                       # 죽은 pid가 남긴 잠금
    monkeypatch.setattr(runlock, "pid_alive", lambda pid: False)
    with runlock.ingest_lock(lock):
        assert lock.read_text() == str(os.getpid())
    assert not lock.exists()


class _EmptyClient(_FakeClient):
    def fetch(self, service, bas_dd):
        self.calls.append((service, bas_dd))
        return []


def test_settle_counts_weekdays_not_calendar_days(monkeypatch, tmp_path):
    """2026-11-30 수정: 월요일 새벽 실행에서 금요일 빈 응답은 아직 휴장일로 적지 않는다 (원본은 달력일 3일이라 적었다)."""
    from datetime import date
    kc = _patch_raw(monkeypatch, tmp_path)
    assert kc.settle_day(date(2026, 11, 30)) == "20261125"          # 월요일 → 3 평일 전 = 수요일
    monkeypatch.setattr(kc, "target_days", lambda today=None: ["20261125", "20261127"])
    stats = kc.collect(_EmptyClient(), today=date(2026, 11, 30))
    assert kc.load_calendar() == {"20261125": False}               # 수요일은 확정, 금요일은 미확인으로 남는다
    assert stats["holidays"] == 1 and stats["unchecked_weekdays"] == 1
