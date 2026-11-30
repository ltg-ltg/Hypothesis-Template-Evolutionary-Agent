"""트랙 B 발굴: 이동 구간, 시드, 편입(중복 제거)·제거 규칙."""
import pandas as pd

from hte.eval.periods import Periods
from hte.run.discover import admit_retire, batch_seeds, member, ordered_new, window

CFG = {"window": {"valid_years": 2, "train_years": 6, "warmup_years": 2, "gap_days": 10}}


def test_window_rolls_with_as_of():
    w = window(pd.Timestamp("2026-12-04"), CFG)
    assert w["segments"]["valid"] == {"start": "2024-12-05", "end": "2026-12-04"}
    assert w["segments"]["train"] == {"start": "2018-12-05", "end": "2024-12-04"}
    assert w["warmup_start"] == "2016-12-05" and w["segments"]["test"]["start"] == "2026-12-05"
    p = Periods(pd.Timestamp(w["warmup_start"]),
                {k: (pd.Timestamp(v["start"]), pd.Timestamp(v["end"]) if v["end"] else None)
                 for k, v in w["segments"].items()}, w["gap_days"])
    p.validate()
    assert p.search_end == pd.Timestamp("2026-12-04")


def test_batch_seeds_unique_by_month():
    assert batch_seeds(pd.Timestamp("2026-12-04"), 4) == [261200, 261201, 261202, 261203]
    assert set(batch_seeds(pd.Timestamp("2027-01-08"), 4)).isdisjoint(batch_seeds(pd.Timestamp("2026-12-04"), 4))
    assert min(batch_seeds(pd.Timestamp("2027-01-08"), 4)) > 29        # 실험 시드와 겹치지 않는다


def _c(run, cid, score):
    return {"run_id": run, "candidate_id": cid, "score": score, "sign": 1, "template": "t", "adopted_exprs": ["x"],
            "status": "selected"}


def test_ordered_new():
    sels = [{"run_id": "D_s261201", "candidates": [_c("D_s261201", "b", 0.5), {**_c("D_s261201", "z", 9), "status": "fail_t"}]},
            {"run_id": "D_s261200", "candidates": [_c("D_s261200", "a", 0.5), _c("D_s261200", "c", 0.7)]}]
    assert [c["candidate_id"] for c in ordered_new(sels)] == ["c", "a", "b"]


def test_admit_dedup_against_pool_and_new_then_retire_oldest():
    pool = [member(_c("A", "p1", 0.9), "A_frozen", "2026-11-30"), member(_c("A", "p2", 0.1), "A_frozen", "2026-11-30")]
    new = [_c("D", "n1", 0.8), _c("D", "n2", 0.7), _c("D", "n3", 0.6)]
    corr = {frozenset({"A:p1", "D:n1"}): 0.75, frozenset({"D:n1", "D:n2"}): -0.71}
    fn = lambda a, b: corr.get(frozenset({a, b}), 0.1)                 # noqa: E731
    reb = {k: k for k in ["A:p1", "A:p2", "D:n1", "D:n2", "D:n3"]}
    members, admitted, rejected, retired = admit_retire(pool, new, reb, fn, 0.7, 3, "D1", "2026-12-05")
    assert [r["key"] for r in rejected] == ["D:n1"] and rejected[0]["dup_of"] == "A:p1"
    assert [m["key"] for m in admitted] == ["D:n2", "D:n3"]            # n1이 거절됐으니 n2는 n1과 비교하지 않는다
    assert [m["key"] for m in retired] == ["A:p2"]                     # 상한 3: 오래된 것 중 점수 낮은 것부터
    assert [m["key"] for m in members] == ["A:p1", "D:n2", "D:n3"]


def test_master_pool_blocks_recent_retired_and_releases_old():
    from hte.run.discover import blocking_retired
    old = {**member(_c("A", "r_old", 0.5), "A_frozen", "2026-11-30"), "retired_at": "2027-01-02"}
    recent = {**member(_c("A", "r_new", 0.5), "A_frozen", "2026-11-30"), "retired_at": "2028-06-03"}
    blockers = blocking_retired([old, recent], "2029-02-01", 2)
    assert [b["key"] for b in blockers] == ["A:r_new"]                 # 제거 후 2년 지난 것은 풀린다
    assert len(blocking_retired([old, recent], "2029-02-01", None)) == 2
    new = [_c("D", "n1", 0.8), _c("D", "n2", 0.7)]
    corr = {frozenset({"A:r_new", "D:n1"}): 0.8, frozenset({"A:r_old", "D:n2"}): 0.9}
    fn = lambda a, b: corr.get(frozenset({a, b}), 0.1)                 # noqa: E731
    reb = {k: k for k in ["A:r_new", "A:r_old", "D:n1", "D:n2"]}
    members, admitted, rejected, retired = admit_retire([], new, reb, fn, 0.7, 30, "D9", "2029-02-01", blockers)
    assert [(r["key"], r["dup_of_status"]) for r in rejected] == [("D:n1", "retired")]
    assert [m["key"] for m in admitted] == ["D:n2"]                    # 오래전에 제거된 r_old와 같아도 편입


def test_retired_record_keeps_exprs_and_date():
    pool = [member(_c("A", f"p{i}", 0.1 * i), "A_frozen", "2026-11-30") for i in range(3)]
    _, _, _, retired = admit_retire(pool, [_c("D", "n", 0.9)], {k: k for k in ["A:p0", "A:p1", "A:p2", "D:n"]},
                                    lambda a, b: 0.0, 0.7, 3, "D1", "2026-12-05")
    assert retired[0]["key"] == "A:p0" and retired[0]["retired_at"] == "2026-12-05"
    assert retired[0]["adopted_exprs"] == ["x"] and retired[0]["retire_batch"] == "D1"
