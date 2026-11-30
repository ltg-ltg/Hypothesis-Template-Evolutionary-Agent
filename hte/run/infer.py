"""운영 신호 산출기 (docs/roadmap.md 1단계). 동결된 V2B_d 선택 파일 → 결합 신호 → 주간 종목 목록.

    python -m hte.run.infer freeze                    # 결합 매니페스트를 한 번 만든다 (운영 결정 3)
    python -m hte.run.infer signal [--date D]         # 신호일 D(기본: 패널 마지막 날)의 종목 목록을 보여 준다
    python -m hte.run.infer record [--date D] [--track B]   # 전진 기록 (추가만). A: artifacts/forward/{D}.json, B: forward/B/{D}.json
    python -m hte.run.infer missed --date D --reason "..."   # 신호를 못 낸 주를 기록한다
    python -m hte.run.infer verify --date D           # 완료 기준: 절단 재현·보고 스크립트 풀 계산 재현

결합 규칙 (roadmap 1단계, 2026-11-30 확정)
1. 입력: artifacts/selections_v2/V2B_d_p2_s{10..29}.json의 status = selected 후보. 파일 해시는 선택 매니페스트와 같아야 한다.
2. 후보 신호 = adopted_exprs 순위 평균, sign 적용 (hte.eval.selection.adopted_signal).
3. 시드 간 중복 제거: 템플릿 점수 내림차순(같으면 시드·후보 id 순)으로 훑으며, 이미 남긴 후보와
   학습+검증 리밸런싱일 신호 순위 상관 |ρ| ≥ 0.7이면 뺀다. 결과는 freeze로 한 번 동결한다.
4. 결합 신호 = 남은 후보 신호들의 횡단면 순위 동일가중 평균 (결측 무시).
5. 종목 목록 = 결합 신호 상위 20% 동일가중 (eval.yaml quantile), 유효 종목 50개 미만이면 신호 없음.

신호 계산 범위는 [warmup_start, 패널 끝]이다. 테스트 보고(report_test)의 풀 계산과 같은 범위이고,
신호일 이후의 데이터는 쓰지 않는다 (모든 연산자가 과거만 본다. tests/test_infer.py의 절단 재현 검사).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import warnings
from datetime import datetime, time, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import ROOT, load_yaml

SEL_DIR = ROOT / "artifacts" / "selections_v2"
SEL_MANIFESTS = [ROOT / "artifacts" / "selections_manifest.json", ROOT / "artifacts" / "selections_manifest_ext.json"]
METHOD_PREFIX = "V2B_d_p2_s"
SEEDS = range(10, 30)
FORWARD_DIR = ROOT / "artifacts" / "forward"
COMBO_MANIFEST = FORWARD_DIR / "combination_manifest.json"
MAX_CORR = 0.7
KST = timezone(timedelta(hours=9))
FORWARD_START = pd.Timestamp("2026-11-25")     # 패널 끝 (운영 결정 1). 전진 구간은 이 날 이후 신호일
FIRST_VALID_SIGNAL = pd.Timestamp("2026-12-04")
ENTRY_DEADLINE = time(9, 0)                     # 진입일 09:00 KST 전에 커밋·푸시해야 유효


# ---------------------------------------------------------------- 입력
def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_selections() -> list[dict]:
    """V2B_d 선택 파일 20개. 해시가 선택 매니페스트와 다르면 멈춘다."""
    known = {}
    for m in SEL_MANIFESTS:
        known.update(json.loads(m.read_text(encoding="utf-8")))
    out = []
    for seed in SEEDS:
        path = SEL_DIR / f"{METHOD_PREFIX}{seed}.json"
        rel = path.relative_to(ROOT).as_posix()
        if rel not in known:
            raise RuntimeError(f"선택 매니페스트에 없는 파일: {rel}")
        h = sha256_file(path)
        if h != known[rel]:
            raise RuntimeError(f"선택 파일 해시 불일치: {rel}")
        sel = json.loads(path.read_text(encoding="utf-8"))
        out.append({**sel, "_seed": seed, "_path": rel, "_sha256": h})
    return out


def ordered_candidates(sels: list[dict]) -> list[dict]:
    """결합 규칙 1·3의 순서: 템플릿 점수 내림차순, 같으면 시드·후보 id 순."""
    cands = [{"run_id": s["run_id"], "seed": s["_seed"], "candidate_id": c["candidate_id"], "score": c["score"],
              "sign": int(c.get("sign", 1)), "template": c.get("template"), "adopted_exprs": list(c["adopted_exprs"])}
             for s in sels for c in s["candidates"] if c["status"] == "selected"]
    return sorted(cands, key=lambda c: (-c["score"], c["seed"], c["candidate_id"]))


def dedup(cands: list[dict], reb_ranks: dict, corr_fn, max_corr: float = MAX_CORR) -> tuple[list[dict], list[dict]]:
    """앞에서부터 훑으며 남긴 후보와 |ρ| ≥ max_corr면 뺀다. reb_ranks: (run_id, candidate_id) → 리밸런싱 순위."""
    kept, dropped = [], []
    for c in cands:
        key = (c["run_id"], c["candidate_id"])
        corrs = [(abs(corr_fn(reb_ranks[key], reb_ranks[(k["run_id"], k["candidate_id"])])), k) for k in kept]
        worst = max(corrs, key=lambda x: x[0]) if corrs else None
        if worst is not None and worst[0] >= max_corr:
            dropped.append({**c, "dup_of": [worst[1]["run_id"], worst[1]["candidate_id"]], "corr": float(worst[0])})
        else:
            kept.append({**c, "max_corr_kept": float(worst[0]) if worst else None})
    return kept, dropped


def combine(rank_signals: list[np.ndarray]) -> np.ndarray:
    """결합 규칙 4: 후보별 횡단면 순위의 동일가중 평균 (결측 무시)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.stack(rank_signals), axis=0).astype(np.float32)


def top_quantile(signal_row: np.ndarray, q: float, min_names: int) -> tuple[np.ndarray, int]:
    """결합 규칙 5: 유효 종목 중 백분위 > 1 − q (평가기 metrics와 같은 정의). 반환 (선택 위치, 유효 종목 수)."""
    import bottleneck as bn
    s = signal_row.astype(np.float64)
    valid = np.isfinite(s)
    n = int(valid.sum())
    if n < min_names:
        return np.array([], dtype=int), n
    pct = bn.nanrankdata(s) / n
    return np.flatnonzero(valid & (pct > 1 - q)), n


# ---------------------------------------------------------------- 계산 환경
class Engine:
    def __init__(self):
        from ..data.panels import Panels
        from ..eval.periods import Periods
        from ..expr.grammar import Grammar
        from ..expr.ops import Ops
        self.g, self.panels, self.periods = Grammar(), Panels.load(), Periods.load()
        self.ops = Ops(self.g.numeric["min_periods_ratio"], self.g.numeric["min_cs_count"])
        self.cfg = load_yaml("eval.yaml")

    def candidate_rank(self, c: dict, ev) -> np.ndarray:
        from ..eval.selection import adopted_signal
        s = adopted_signal(c["adopted_exprs"], self.g, ev, self.ops).astype(np.float64)
        return self.ops.rank(-s if c["sign"] == -1 else s)

    def full_evaluator(self, end=None):
        from ..expr.evaluate import Evaluator
        rows = self.panels.rows(self.periods.warmup_start, end or self.panels.dates[-1])
        return Evaluator.from_panels(self.g, self.panels, rows=rows), rows

    def panel_fingerprint(self) -> dict:
        meta = self.panels.dir / "meta.json"
        m = self.panels.meta
        return {"meta_sha256": sha256_file(meta), "built_at": m.get("built_at"), "start": m.get("start"),
                "end": m.get("end"), "shape": m.get("shape"), "inputs": m.get("inputs")}


def git_state() -> dict:
    def run(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = run("status", "--porcelain", "--", "hte", "config")
    return {"commit": run("rev-parse", "HEAD"), "code_dirty": bool(dirty)}


# ---------------------------------------------------------------- freeze
def freeze() -> dict:
    from ..eval.metrics import EvalData, signal_corr
    from ..expr.evaluate import Evaluator
    if COMBO_MANIFEST.exists():
        raise SystemExit(f"이미 동결됐다: {COMBO_MANIFEST} (운영 결정 3: 한 번만 만든다)")
    sels = load_selections()
    cands = ordered_candidates(sels)
    eng = Engine()
    data = EvalData.build(eng.panels)                  # 탐색 모드: 학습+검증만 (선택 규칙과 같은 범위)
    ev = Evaluator.from_panels(eng.g, eng.panels, rows=data.rows)
    from ..eval.selection import adopted_signal
    reb = {}
    for c in cands:
        s = adopted_signal(c["adopted_exprs"], eng.g, ev, eng.ops)
        s = -s if c["sign"] == -1 else s
        reb[(c["run_id"], c["candidate_id"])] = np.vstack([data.signal_at_rebalances(s, seg) for seg in ("train", "valid")])
        print(f"  {c['run_id']:16} {c['candidate_id']:16} 점수 {c['score']:.3f}", flush=True)
    kept, dropped = dedup(cands, reb, signal_corr)
    out = {
        "created_at": datetime.now(KST).isoformat(timespec="seconds"),
        "rule": "docs/roadmap.md 1단계 결합 규칙 1~5, 운영 결정 3 (2026-11-30)",
        "max_corr": MAX_CORR, "corr_segments": ["train", "valid"],
        "selections": {s["_path"]: s["_sha256"] for s in sels},
        "n_input": len(cands), "n_kept": len(kept),
        "kept": kept, "dropped": dropped,
        "panel": eng.panel_fingerprint(), "git": git_state(),
    }
    FORWARD_DIR.mkdir(parents=True, exist_ok=True)
    COMBO_MANIFEST.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"입력 {len(cands)}개 → 남김 {len(kept)}개, 중복 제거 {len(dropped)}개 → {COMBO_MANIFEST}")
    return out


def load_combination() -> tuple[dict, str]:
    if not COMBO_MANIFEST.exists():
        raise SystemExit("결합 매니페스트가 없다. 먼저 `python -m hte.run.infer freeze`")
    man = json.loads(COMBO_MANIFEST.read_text(encoding="utf-8"))
    sels = load_selections()                            # 선택 파일이 동결 때와 같은지
    now = {s["_path"]: s["_sha256"] for s in sels}
    if now != man["selections"]:
        raise RuntimeError("선택 파일이 결합 매니페스트를 만들 때와 다르다")
    return man, sha256_file(COMBO_MANIFEST)


# ---------------------------------------------------------------- 신호일 점검
def krx_calendar() -> dict[str, bool]:
    from ..ingest.krx_collect import load_calendar
    return load_calendar()


def check_signal_date(dates: pd.DatetimeIndex, d: pd.Timestamp, cal: dict[str, bool],
                      confirmed_holidays: set[str], now: datetime) -> list[str]:
    """신호일 d가 그 주의 마지막 거래일이고, 그 주에 빠진 평일이 없는지. 문제 목록을 돌려준다 (비면 통과).

    - d는 패널에 있어야 한다.
    - d가 속한 ISO 주의 평일 중 패널에 없는 날은 KRX 달력에서 휴장(False)이어야 하고,
      사용자가 --confirm-holiday로 확인해야 한다 (2026-11-27처럼 휴장으로 잘못 적힌 날을 잡기 위해).
    - d 뒤의 그 주 평일이 남아 있으면, 그날이 휴장으로 확인됐거나 이미 지났는데 패널에 없어야 한다.
    """
    problems = []
    if d not in dates:
        return [f"신호일 {d.date()}이 패널에 없다 (패널 끝 {dates[-1].date()})"]
    week = pd.bdate_range(d - pd.Timedelta(days=d.weekday()), periods=5)
    for day in week:
        key = day.strftime("%Y%m%d")
        if day in dates:
            if day > d:
                problems.append(f"{day.date()}가 패널에 있다: {d.date()}는 그 주의 마지막 거래일이 아니다")
            continue
        if day > d and now.date() <= day.date():
            problems.append(f"{day.date()}가 아직 끝나지 않았다: 그 주의 마지막 거래일을 알 수 없다")
        elif cal.get(key) is True:
            problems.append(f"{day.date()}는 KRX 달력에서 거래일인데 패널에 없다 (패널 재빌드 필요)")
        elif key in confirmed_holidays:
            continue                                   # 사람이 확인한 휴장일 (달력 확정 전이어도 된다)
        elif cal.get(key) is not False:
            problems.append(f"{day.date()}(평일)가 패널에 없고 KRX 달력에서 휴장으로 확인되지 않았다 (수집 누락?)")
        else:
            problems.append(f"{day.date()}가 휴장으로 적혀 있다. 실제 휴장이면 config/krx_holidays.yaml에 넣거나 "
                            f"--confirm-holiday {key}")
    return problems


def library_holidays(start="2010-01-04") -> set[str]:
    """exchange_calendars XKRX 달력의 평일 휴장일. 2026-11-30 확인: 수집한 KRX 달력과 4,410일 중 4,409일 일치
    (불일치 2026-07-17 제헌절: 라이브러리가 새 휴장일을 늦게 반영). 그래서 config/krx_holidays.yaml과 합쳐 쓴다."""
    import exchange_calendars as xc
    cal = xc.get_calendar("XKRX", start=start)
    sessions = set(cal.sessions)
    days = pd.bdate_range(start, cal.last_session)
    return {d.strftime("%Y%m%d") for d in days if d not in sessions}


def confirmed_holidays(extra=()) -> set[str]:
    """휴장일 = exchange_calendars XKRX ∪ config/krx_holidays.yaml(수동) ∪ 명령줄."""
    manual = {str(x) for x in (load_yaml("krx_holidays.yaml").get("confirmed") or [])}
    return library_holidays() | manual | {str(x) for x in extra}


def entry_deadline(signal_date: pd.Timestamp, cal: dict[str, bool]) -> tuple[pd.Timestamp, datetime]:
    """진입일 = 신호일 다음 평일 중 휴장으로 적히지 않은 첫날. 마감 = 그날 09:00 KST."""
    day = signal_date + pd.offsets.BDay(1)
    while cal.get(day.strftime("%Y%m%d")) is False:
        day += pd.offsets.BDay(1)
    return day, datetime.combine(day.date(), ENTRY_DEADLINE, tzinfo=KST)


# ---------------------------------------------------------------- signal / record
def track_candidates(track: str) -> tuple[list[dict], dict]:
    """트랙 A = 동결 결합 매니페스트의 후보, 트랙 B = 발굴 풀 (artifacts/forward/pool_B.json)의 현재 후보."""
    if track == "A":
        man, man_hash = load_combination()
        return man["kept"], {"combination_manifest_sha256": man_hash, "selections": man["selections"]}
    from .discover import POOL
    if not POOL.exists():
        raise SystemExit("트랙 B 풀이 없다 (python -m hte.run.discover init-pool)")
    pool = json.loads(POOL.read_text(encoding="utf-8"))
    return pool["members"], {"pool_B_sha256": sha256_file(POOL), "pool_B_version": pool["version"],
                             "pool_B_batch": pool["batch"]}


def compute(date: str | None, confirmed: set[str], now: datetime, track: str = "A") -> dict:
    cands, provenance = track_candidates(track)
    eng = Engine()
    dates = eng.panels.dates
    d = pd.Timestamp(date) if date else dates[-1]
    cal = krx_calendar()
    problems = check_signal_date(dates, d, cal, confirmed, now)
    if problems:
        raise SignalDateError(problems)
    ev, rows = eng.full_evaluator()
    local = dates[rows].get_loc(d)
    ranks = [eng.candidate_rank(c, ev)[local] for c in cands]
    sig = combine([r[None, :] for r in ranks])[0]
    q, min_names = eng.cfg["quantile"], eng.cfg["min_names"]
    pick, n_valid = top_quantile(sig, q, min_names)
    tickers = eng.panels.tickers
    names = eng.panels.meta.get("names") or [None] * len(tickers)
    univ = int(np.asarray(eng.panels.universe[dates.get_loc(d)]).sum())
    entry, deadline = entry_deadline(d, cal)
    order = pick[np.argsort(-sig[pick], kind="stable")]
    holdings = [{"ticker": tickers[i], "name": names[i], "weight": 1.0 / len(pick), "signal": float(sig[i])}
                for i in order] if len(pick) else []
    return {"signal_date": str(d.date()), "entry_date": str(entry.date()), "deadline": deadline.isoformat(),
            "n_universe": univ, "n_valid_signal": n_valid, "n_holdings": len(holdings),
            "quantile": q, "min_names": min_names, "holdings": holdings,
            "track": track,
            "candidates": [[c["run_id"], c["candidate_id"]] + ([c["batch"], c["admitted_at"]] if track == "B" else [])
                           for c in cands],
            **provenance,
            "panel": eng.panel_fingerprint(), "git": git_state(),
            "confirmed_holidays": sorted(confirmed)}


def verify(date: str, run_id: str = "V2B_d_p2_s10") -> dict:
    """완료 기준 확인 (roadmap 1단계).
    (가) 절단 재현: 신호일 D까지의 패널만으로 계산한 결합 신호 = 전체 패널로 계산한 D의 결합 신호 (미래 정보 없음).
    (나) 보고 재현: 실행 하나의 선택 후보로 이 모듈의 결합 = report_test.pool_test의 풀 신호 계산."""
    from ..eval.selection import adopted_signal
    man, _ = load_combination()
    eng = Engine()
    d = pd.Timestamp(date)
    ev_full, rows_full = eng.full_evaluator()
    ev_cut, rows_cut = eng.full_evaluator(end=d)
    i_full = eng.panels.dates[rows_full].get_loc(d)
    full = combine([eng.candidate_rank(c, ev_full)[i_full][None, :] for c in man["kept"]])[0]
    cut = combine([eng.candidate_rank(c, ev_cut)[-1][None, :] for c in man["kept"]])[0]
    both = np.isfinite(full) & np.isfinite(cut)
    out = {"date": str(d.date()), "n_full": int(np.isfinite(full).sum()), "n_cut": int(np.isfinite(cut).sum()),
           "max_abs_diff_truncation": float(np.max(np.abs(full[both] - cut[both]))) if both.any() else None,
           "same_valid_mask": bool((np.isfinite(full) == np.isfinite(cut)).all())}
    sel = next(s for s in load_selections() if s["run_id"] == run_id)
    cands = [c for c in ordered_candidates([sel])]
    mine = combine([eng.candidate_rank(c, ev_full)[i_full][None, :] for c in cands])[0]
    rks = []                                            # report_test.pool_test 그대로
    for c in cands:
        sig = adopted_signal(c["adopted_exprs"], eng.g, ev_full, eng.ops).astype(np.float64)
        rks.append(eng.ops.rank(-sig if c["sign"] == -1 else sig)[i_full])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ref = np.nanmean(np.stack(rks), axis=0).astype(np.float32)
    ok = np.isfinite(mine) & np.isfinite(ref)
    out.update({"report_run": run_id, "report_n_candidates": len(cands),
                "report_max_abs_diff": float(np.max(np.abs(mine[ok] - ref[ok]))) if ok.any() else None,
                "report_same_valid_mask": bool((np.isfinite(mine) == np.isfinite(ref)).all())})
    return out


class SignalDateError(RuntimeError):
    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


def record_path(signal_date: str, track: str = "A") -> Path:
    """트랙 A: artifacts/forward/{신호일}.json (처음 등록한 경로 그대로), 트랙 B: artifacts/forward/B/{신호일}.json."""
    return FORWARD_DIR / f"{signal_date}.json" if track == "A" else FORWARD_DIR / "B" / f"{signal_date}.json"


def status_for(signal_date: pd.Timestamp, deadline: datetime, now: datetime) -> str:
    if signal_date <= FORWARD_START:
        return "pre_forward"
    return "valid" if now < deadline else "late"


def write_record(rec: dict) -> Path:
    path = record_path(rec["signal_date"], rec.get("track", "A"))
    if path.exists():
        raise SystemExit(f"이미 기록이 있다 (고치지 않는다): {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["freeze", "signal", "record", "missed", "verify"])
    ap.add_argument("--date", default=None)
    ap.add_argument("--confirm-holiday", nargs="*", default=[], help="신호 주에 휴장으로 적힌 평일 (YYYYMMDD)을 확인한다")
    ap.add_argument("--reason", default=None)
    ap.add_argument("--track", choices=["A", "B"], default="A", help="A = 동결 후보, B = 동결 + 발굴 풀")
    args = ap.parse_args()
    now = datetime.now(KST)
    if args.cmd == "freeze":
        freeze()
        return
    if args.cmd == "verify":
        if not args.date:
            raise SystemExit("verify에는 --date가 필요하다 (과거 신호일)")
        print(json.dumps(verify(args.date), ensure_ascii=False, indent=1))
        return
    if args.cmd == "missed":
        if not (args.date and args.reason):
            raise SystemExit("missed에는 --date와 --reason이 필요하다")
        rec = {"signal_date": str(pd.Timestamp(args.date).date()), "track": args.track, "status": "missed",
               "reason": args.reason,
               "written_at": now.isoformat(timespec="seconds"), "git": git_state()}
        print(write_record(rec))
        return
    try:
        rec = compute(args.date, confirmed_holidays(args.confirm_holiday), now, args.track)
    except SignalDateError as e:
        print("신호를 낼 수 없다:")
        for p in e.problems:
            print("  -", p)
        raise SystemExit(2)
    print(f"[트랙 {rec['track']}, 후보 {len(rec['candidates'])}개] 신호일 {rec['signal_date']} → 진입 {rec['entry_date']} (마감 {rec['deadline']}), "
          f"유니버스 {rec['n_universe']}, 유효 신호 {rec['n_valid_signal']}, 보유 {rec['n_holdings']}")
    for h in rec["holdings"][:10]:
        print(f"  {h['ticker']} {h['name'] or '':12} {h['signal']:.3f}")
    if args.cmd == "signal":
        return
    if rec["git"]["code_dirty"]:
        raise SystemExit("hte/ 또는 config/에 커밋하지 않은 변경이 있다. 커밋한 코드로만 기록한다")
    rec["status"] = status_for(pd.Timestamp(rec["signal_date"]), datetime.fromisoformat(rec["deadline"]), now)
    rec["written_at"] = now.isoformat(timespec="seconds")
    print(f"상태 {rec['status']} → {write_record(rec)}")


if __name__ == "__main__":
    main()
