"""운영 신호 산출기: 결합 규칙(순서, 중복 제거, 결측, 부호, 상위 분위)과 신호일 점검."""
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from hte.run import infer
from hte.run.infer import (KST, check_signal_date, combine, dedup, entry_deadline, ordered_candidates, status_for,
                           top_quantile)


def _sel(seed, cands):
    return {"run_id": f"V2B_d_p2_s{seed}", "_seed": seed,
            "candidates": [{"candidate_id": cid, "score": sc, "status": st, "adopted_exprs": ["x"], "sign": sg}
                           for cid, sc, st, sg in cands]}


def test_ordered_candidates_score_then_seed_then_id():
    sels = [_sel(12, [("b", 0.2, "selected", 1), ("z", 0.9, "dup_corr", 1)]),
            _sel(10, [("c", 0.2, "selected", -1), ("a", 0.2, "selected", 1)]),
            _sel(11, [("d", 0.5, "selected", 1)])]
    out = ordered_candidates(sels)
    assert [(c["seed"], c["candidate_id"]) for c in out] == [(11, "d"), (10, "a"), (10, "c"), (12, "b")]
    assert out[2]["sign"] == -1


def test_dedup_keeps_first_and_uses_abs_corr():
    cands = [{"run_id": r, "candidate_id": r} for r in ("A", "B", "C", "D")]
    corr = {frozenset("AB"): 0.69, frozenset("AC"): -0.75, frozenset("BC"): 0.1,
            frozenset("AD"): 0.2, frozenset("BD"): 0.7, frozenset("CD"): 0.0}
    ranks = {(r, r): r for r in "ABCD"}
    kept, dropped = dedup(cands, ranks, lambda a, b: corr[frozenset(a + b)])
    assert [k["run_id"] for k in kept] == ["A", "B"]
    assert [(d["run_id"], d["dup_of"][0]) for d in dropped] == [("C", "A"), ("D", "B")]   # |−0.75|, 경계 0.7은 중복
    assert dropped[0]["corr"] == pytest.approx(0.75)


def test_combine_ignores_missing():
    a = np.array([[0.2, np.nan, 1.0]])
    b = np.array([[0.4, 0.6, np.nan]])
    c = np.array([[np.nan, np.nan, np.nan]])
    out = combine([a, b, c])
    assert out[0, 0] == pytest.approx(0.3) and out[0, 1] == pytest.approx(0.6) and out[0, 2] == pytest.approx(1.0)


def test_top_quantile_matches_eval_definition():
    s = np.r_[np.arange(10, dtype=float), np.nan]
    pick, n = top_quantile(s, 0.2, 5)
    assert n == 10 and list(pick) == [8, 9]                       # 백분위 > 0.8
    pick, n = top_quantile(s, 0.2, 11)
    assert len(pick) == 0 and n == 10                             # 유효 종목 부족이면 신호 없음


def _dates(*days):
    return pd.DatetimeIndex(pd.to_datetime(list(days)))


NOW = datetime(2026, 12, 6, 18, 0, tzinfo=KST)                   # 일요일 저녁


def test_signal_date_ok_on_full_week():
    dates = _dates("2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04")
    assert check_signal_date(dates, pd.Timestamp("2026-12-04"), {}, set(), NOW) == []


def test_signal_date_flags_missing_weekday_and_unconfirmed_holiday():
    dates = _dates("2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26")
    d = pd.Timestamp("2026-11-26")
    # 11-27이 달력에 없다 → 수집 누락
    assert any("수집 누락" in p for p in check_signal_date(dates, d, {}, set(), NOW))
    # 휴장으로 적혀 있지만 확인 안 함 → 확인 요구
    cal = {"20261127": False}
    assert any("--confirm-holiday 20261127" in p for p in check_signal_date(dates, d, cal, set(), NOW))
    # 달력 확정 전이어도 사람이 확인한 휴장일이면 통과 (금요일 휴장을 일요일에 점검하는 경우)
    assert check_signal_date(dates, d, {}, {"20261127"}, NOW) == []
    # 달력은 거래일인데 패널에 없으면 확인해도 통과하지 않는다
    assert any("패널 재빌드" in p for p in check_signal_date(dates, d, {"20261127": True}, {"20261127"}, NOW))
    # 확인하면 통과
    assert check_signal_date(dates, d, cal, {"20261127"}, NOW) == []


def test_signal_date_not_last_of_week_or_week_unfinished():
    dates = _dates("2026-11-30", "2026-12-01", "2026-12-02")
    early = datetime(2026, 12, 2, 20, 0, tzinfo=KST)
    probs = check_signal_date(dates, pd.Timestamp("2026-12-01"), {}, set(), early)
    assert any("마지막 거래일이 아니다" in p for p in probs)
    probs = check_signal_date(dates, pd.Timestamp("2026-12-02"), {}, set(), early)
    assert any("아직 끝나지 않았다" in p for p in probs)
    assert check_signal_date(dates, pd.Timestamp("2026-12-09"), {}, set(), early)[0].startswith("신호일")


def test_entry_deadline_skips_holidays_and_status():
    entry, deadline = entry_deadline(pd.Timestamp("2026-12-04"), {"20261207": False})
    assert entry == pd.Timestamp("2026-12-08") and deadline.hour == 9 and deadline.tzinfo == KST
    entry, deadline = entry_deadline(pd.Timestamp("2026-12-04"), {})
    assert entry == pd.Timestamp("2026-12-07")
    assert status_for(pd.Timestamp("2026-12-04"), deadline, datetime(2026, 12, 7, 8, 59, tzinfo=KST)) == "valid"
    assert status_for(pd.Timestamp("2026-12-04"), deadline, datetime(2026, 12, 7, 9, 0, tzinfo=KST)) == "late"
    assert status_for(pd.Timestamp("2026-11-20"), deadline, datetime(2026, 11, 1, tzinfo=KST)) == "pre_forward"


def test_write_record_is_append_only(tmp_path, monkeypatch):
    monkeypatch.setattr(infer, "FORWARD_DIR", tmp_path)
    infer.write_record({"signal_date": "2026-12-04", "status": "valid"})
    with pytest.raises(SystemExit):
        infer.write_record({"signal_date": "2026-12-04", "status": "late"})


def test_confirmed_holidays_combines_library_and_manual():
    h = infer.confirmed_holidays(["20990101"])
    assert {"20261225", "20261231", "20260717", "20990101"} <= h        # 라이브러리 + 수동(제헌절) + 명령줄
    assert "20261204" not in h


def test_record_path_by_track(tmp_path, monkeypatch):
    monkeypatch.setattr(infer, "FORWARD_DIR", tmp_path)
    assert infer.record_path("2026-12-04") == tmp_path / "2026-12-04.json"
    assert infer.record_path("2026-12-04", "B") == tmp_path / "B" / "2026-12-04.json"
    infer.write_record({"signal_date": "2026-12-04", "track": "B", "status": "valid"})
    assert (tmp_path / "B" / "2026-12-04.json").exists() and not (tmp_path / "2026-12-04.json").exists()
