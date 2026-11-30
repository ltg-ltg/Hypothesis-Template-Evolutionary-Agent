"""꾸준한 발굴 (트랙 B): 이동 구간으로 V2B_d 탐색을 돌려 새 후보를 풀에 더한다. 설정 config/discovery.yaml.

    python -m hte.run.discover init-pool          # 트랙 B 풀을 동결 후보(트랙 A 결합 매니페스트)로 시작한다 (한 번)
    python -m hte.run.discover run                # 배치 하나: 구간 → 대조군 → 탐색 → 선택 → 편입·제거 → 커밋·푸시
    python -m hte.run.discover run --no-commit --runs 1 --budget 30 --control-templates 10   # 작은 리허설

배치 (기준일 as_of = 패널 마지막 날, 배치 id = D{as_of})
1. 구간: 검증 (as_of − 2년, as_of], 학습 그 앞 6년, 준비 2년. artifacts/discovery/{배치}/periods.yaml
   하위 프로세스에 HTE_PERIODS_FILE로 넘긴다 (hte.eval.periods).
2. 대조군: 그 구간으로 무작위 템플릿을 평가해 통과 기준 τ를 만든다 (HTE_CONTROL_PATTERN = ctl_{배치}_s*).
3. 탐색: method_v2 --variant B (V2B_d 그대로) 실행 4개. 시드는 기준일에서 정한다.
4. 선택: protocol_v2 선택 규칙 그대로 (새로움 관문 포함) → artifacts/discovery/{배치}/selections/
5. 편입: 선택 후보를 점수 내림차순(같으면 시드·후보 id)으로 훑으며, 마스터 풀(현재 풀 + 이번에 넣은 것 + 제거 후
   retired_block_years년이 안 지난 제거 후보)과 배치 구간 학습+검증의 리밸런싱 신호 순위 상관 |ρ| ≥ 0.7이면 넣지 않는다.
   풀이 30개를 넘으면 편입이 오래된 것부터 빼서 pool_B.json의 retired로 옮긴다 (수식까지 보관).
6. 기록: artifacts/forward/pool_B.json (현재 풀), pool_B_history.jsonl (편입·제거 사건), discovery/{배치}.json (배치 요약).
   커밋·푸시한다. 다음 주간 기록부터 트랙 B 신호에 반영된다.

중간에 멈추면 다시 실행하면 이어서 한다 (끝난 대조군·탐색·선택은 건너뛴다). 배치 요약이 있으면 그 배치는 끝난 것이다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd
import yaml

from ..config import ROOT, load_yaml

FORWARD_DIR = ROOT / "artifacts" / "forward"
POOL = FORWARD_DIR / "pool_B.json"
POOL_HISTORY = FORWARD_DIR / "pool_B_history.jsonl"
SUMMARY_DIR = FORWARD_DIR / "discovery"
WORK_DIR = ROOT / "artifacts" / "discovery"
LOG_FH = None


def log(msg: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    if LOG_FH is not None:
        LOG_FH.write(line + "\n")
        LOG_FH.flush()
    if sys.stdout is not None:
        print(line, flush=True)


# ---------------------------------------------------------------- 구간·시드
def window(as_of: pd.Timestamp, cfg: dict) -> dict:
    w = cfg["window"]
    valid_start = as_of - pd.DateOffset(years=w["valid_years"]) + pd.Timedelta(days=1)
    train_start = valid_start - pd.DateOffset(years=w["train_years"])
    warmup = train_start - pd.DateOffset(years=w["warmup_years"])
    d = lambda x: str(pd.Timestamp(x).date())   # noqa: E731
    return {"warmup_start": d(warmup),
            "segments": {"train": {"start": d(train_start), "end": d(valid_start - pd.Timedelta(days=1))},
                         "valid": {"start": d(valid_start), "end": d(as_of)},
                         "test": {"start": d(as_of + pd.Timedelta(days=1)), "end": None}},
            "gap_days": int(w["gap_days"])}


def batch_seeds(as_of: pd.Timestamp, n: int) -> list[int]:
    """기준일 연·월에서 정하는 시드 (실험 사다리 시드 0~29와 겹치지 않는다). 예: 2026-12 → 261200, 261201, ..."""
    base = ((as_of.year % 100) * 100 + as_of.month) * 100
    return [base + i for i in range(n)]


# ---------------------------------------------------------------- 풀
def member(c: dict, batch: str, admitted_at: str) -> dict:
    return {"key": f"{c['run_id']}:{c['candidate_id']}", "run_id": c["run_id"], "candidate_id": c["candidate_id"],
            "score": float(c["score"]), "sign": int(c.get("sign", 1)), "template": c.get("template"),
            "adopted_exprs": list(c["adopted_exprs"]), "batch": batch, "admitted_at": admitted_at}


def load_pool() -> dict:
    if not POOL.exists():
        raise SystemExit("트랙 B 풀이 없다. 먼저 `python -m hte.run.discover init-pool`")
    return json.loads(POOL.read_text(encoding="utf-8"))


def write_pool(pool: dict, events: list[dict]) -> None:
    FORWARD_DIR.mkdir(parents=True, exist_ok=True)
    POOL.write_text(json.dumps(pool, ensure_ascii=False, indent=1), encoding="utf-8")
    with POOL_HISTORY.open("a", encoding="utf-8") as fh:
        for e in events:
            fh.write(json.dumps(e, ensure_ascii=False) + "\n")


def init_pool() -> None:
    from .infer import COMBO_MANIFEST
    if POOL.exists():
        raise SystemExit(f"이미 있다: {POOL}")
    man = json.loads(COMBO_MANIFEST.read_text(encoding="utf-8"))
    day = man["created_at"][:10]
    members = [member(c, "A_frozen", day) for c in man["kept"]]
    pool = {"version": 1, "updated_at": datetime.now().isoformat(timespec="seconds"), "batch": "A_frozen",
            "members": members, "retired": []}
    write_pool(pool, [{"event": "init", "batch": "A_frozen", "at": pool["updated_at"], "key": m["key"]} for m in members])
    log(f"트랙 B 풀 시작: 동결 후보 {len(members)}개 → {POOL}")


def ordered_new(sels: list[dict]) -> list[dict]:
    seed = lambda r: int(r.rsplit("_s", 1)[1])    # noqa: E731
    cands = [{**c, "run_id": s["run_id"]} for s in sels for c in s["candidates"] if c["status"] == "selected"]
    return sorted(cands, key=lambda c: (-c["score"], seed(c["run_id"]), c["candidate_id"]))


def blocking_retired(retired: list[dict], today: str, block_years) -> list[dict]:
    """편입을 막는 제거 후보: 제거 후 block_years년이 안 지난 것 (None이면 전부, 영구 차단)."""
    if block_years is None:
        return list(retired)
    cutoff = pd.Timestamp(today) - pd.DateOffset(years=block_years)
    return [r for r in retired if pd.Timestamp(r["retired_at"]) > cutoff]


def admit_retire(pool_members: list[dict], new: list[dict], reb: dict, corr_fn, max_corr: float, max_size: int,
                 batch: str, today: str, retired_block: list[dict] = ()) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """반환 (새 풀, 편입, 중복으로 거절, 제거). reb: key → 리밸런싱 순위 (배치 구간).
    중복 비교 대상 = 마스터 풀: 현재 풀 + 이번에 편입한 것 + 차단 기간 안의 제거 후보 (retired_block)."""
    members = list(pool_members)
    admitted, rejected = [], []
    for c in new:
        m = member(c, batch, today)
        corrs = [(abs(corr_fn(reb[m["key"]], reb[x["key"]])), x["key"], "active") for x in members] + \
                [(abs(corr_fn(reb[m["key"]], reb[x["key"]])), x["key"], "retired") for x in retired_block]
        worst = max(corrs, key=lambda x: x[0]) if corrs else None
        if worst is not None and worst[0] >= max_corr:
            rejected.append({**m, "dup_of": worst[1], "dup_of_status": worst[2], "corr": float(worst[0])})
            continue
        m["max_corr_pool"] = float(worst[0]) if worst else None
        members.append(m)
        admitted.append(m)
    retired = []
    while len(members) > max_size:
        oldest = min(members, key=lambda x: (x["admitted_at"], x["score"]))
        members.remove(oldest)
        retired.append({**oldest, "retired_at": today, "retire_batch": batch})
    return members, admitted, rejected, retired


# ---------------------------------------------------------------- 하위 프로세스
def run_all(cmds: list[tuple[str, list[str]]], env: dict, parallel: int, log_dir) -> dict[str, int]:
    log_dir.mkdir(parents=True, exist_ok=True)

    def one(item):
        name, cmd = item
        with open(log_dir / f"{name}.log", "a", encoding="utf-8") as fh:
            log(f"  시작 {name}: {' '.join(cmd[2:])}")
            rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
            log(f"  끝 {name}: exit {rc}")
            return name, rc

    with ThreadPoolExecutor(max_workers=parallel) as ex:
        return dict(ex.map(one, cmds))


def sha256(path) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def run_batch(args) -> str:
    from ..data.panels import Panels
    from ..eval.periods import PERIODS_ENV
    from ..eval.selection import CONTROL_ENV
    cfg = load_yaml("discovery.yaml")
    if args.runs:
        cfg["search"]["runs_per_batch"] = args.runs
    if args.budget:
        cfg["search"]["budget"] = args.budget
    if args.control_templates:
        cfg["control"]["templates_per_run"] = args.control_templates
    pool = load_pool()
    as_of = Panels.load().dates[-1]
    batch = args.batch_id or (f"R{as_of:%Y%m%d}_{datetime.now():%H%M}" if args.no_commit else f"D{as_of:%Y%m%d}")
    if args.no_commit and batch.startswith("D"):
        raise SystemExit("리허설(--no-commit)은 D로 시작하는 배치 id를 쓰지 않는다 (실제 배치가 축소 결과를 재사용하지 않게)")
    summary_path = SUMMARY_DIR / f"{batch}.json"
    if summary_path.exists():
        return f"배치 {batch}는 이미 끝났다 ({summary_path})"
    work = WORK_DIR / batch
    work.mkdir(parents=True, exist_ok=True)
    win = window(as_of, cfg)
    (work / "periods.yaml").write_text(yaml.safe_dump(win, allow_unicode=True, sort_keys=False), encoding="utf-8")
    log(f"배치 {batch}: 기준일 {as_of.date()}, 학습 {win['segments']['train']}, 검증 {win['segments']['valid']}")
    py = sys.executable.replace("pythonw.exe", "python.exe")
    env = {**os.environ, PERIODS_ENV: str(work / "periods.yaml"), CONTROL_ENV: f"ctl_{batch}_s*",
           "PYTHONIOENCODING": "utf-8"}

    # 2. 대조군
    ctl_dir = ROOT / "artifacts" / "control"
    cmds = []
    for k in range(cfg["control"]["runs"]):
        rid = f"ctl_{batch}_s{k}"
        if not (ctl_dir / f"{rid}.parquet").exists() or args.redo_control:
            cmds.append((rid, [py, "-m", "hte.run.control", "--n", str(cfg["control"]["templates_per_run"]),
                               "--seed", str(k), "--run-id", rid]))
    rcs = run_all(cmds, env, cfg["search"]["parallel"], work / "logs")
    if any(rcs.values()):
        raise RuntimeError(f"대조군 실패: {rcs}")

    # 3. 탐색
    s = cfg["search"]
    seeds = batch_seeds(as_of, s["runs_per_batch"])
    run_ids = [f"{batch}_s{sd}" for sd in seeds]
    cmds = [(rid, [py, "-m", "hte.run.method_v2", "--variant", s["variant"], "--model", s["model"],
                   "--budget", str(s["budget"]), "--seed", str(sd), "--run-id", rid])
            for rid, sd in zip(run_ids, seeds) if not (ROOT / "artifacts" / "runs" / rid / "summary.json").exists()]
    rcs = run_all(cmds, env, s["parallel"], work / "logs")
    ok_runs = [r for r in run_ids if (ROOT / "artifacts" / "runs" / r / "summary.json").exists()]
    failed = [r for r in run_ids if r not in ok_runs]
    if not ok_runs:
        raise RuntimeError(f"탐색 실행이 모두 실패했다: {rcs}")

    # 4. 선택
    sel_dir = work / "selections"
    rc = run_all([("select", [py, "-m", "hte.run.select", "--protocol", cfg["selection_protocol"], "--sel-dir",
                              str(sel_dir), "--runs", *ok_runs])], env, 1, work / "logs")["select"]
    if rc:
        raise RuntimeError("선택 실패")
    sels = [json.loads((sel_dir / f"{r}.json").read_text(encoding="utf-8")) for r in ok_runs]

    # 5. 편입 (이 프로세스에서 배치 구간으로 계산)
    os.environ[PERIODS_ENV] = env[PERIODS_ENV]
    from ..eval.metrics import EvalData, signal_corr
    from ..eval.selection import adopted_signal
    from ..expr.evaluate import Evaluator
    from ..expr.grammar import Grammar
    from ..expr.ops import Ops
    g, panels = Grammar(), Panels.load()
    data = EvalData.build(panels)
    ev = Evaluator.from_panels(g, panels, rows=data.rows)
    ops = Ops(g.numeric["min_periods_ratio"], g.numeric["min_cs_count"])
    new = ordered_new(sels)
    reb = {}
    today = datetime.now().strftime("%Y-%m-%d")
    blockers = blocking_retired(pool.get("retired", []), today, cfg["pool"].get("retired_block_years"))
    for c in [*pool["members"], *blockers, *[member(c, batch, "") for c in new]]:
        sig = adopted_signal(c["adopted_exprs"], g, ev, ops)
        sig = -sig if c["sign"] == -1 else sig
        reb[c["key"]] = np.vstack([data.signal_at_rebalances(sig, seg) for seg in ("train", "valid")])
    members, admitted, rejected, retired = admit_retire(pool["members"], new, reb, signal_corr,
                                                        cfg["pool"]["max_corr"], cfg["pool"]["max_size"], batch, today,
                                                        blockers)

    # 6. 기록
    summ = {"batch": batch, "as_of": str(as_of.date()), "window": win, "config_version": cfg["version"],
            "seeds": seeds, "runs_ok": ok_runs, "runs_failed": failed,
            "n_selected": {s_["run_id"]: s_["n_selected"] for s_ in sels},
            "selection_sha256": {f"{r}.json": sha256(sel_dir / f"{r}.json") for r in ok_runs},
            "llm_cost_usd": sum((json.loads((ROOT / "artifacts" / "runs" / r / "summary.json").read_text(
                encoding="utf-8")).get("llm") or {}).get("cost") or 0 for r in ok_runs),
            "pool_before": len(pool["members"]), "pool_after": len(members),
            "admitted": [m["key"] for m in admitted],
            "rejected": [{"key": r["key"], "dup_of": r["dup_of"], "dup_of_status": r["dup_of_status"], "corr": r["corr"]}
                         for r in rejected],
            "n_retired_blocking": len(blockers), "n_retired_total": len(pool.get("retired", [])),
            "retired": [m["key"] for m in retired], "finished_at": datetime.now().isoformat(timespec="seconds")}
    if args.no_commit:
        (work / "summary_dry.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
        return f"리허설 끝 (풀 변경·커밋 안 함): 선택 {sum(summ['n_selected'].values())}, 편입 {len(admitted)}, " \
               f"거절 {len(rejected)}, 제거 {len(retired)} → {work / 'summary_dry.json'}"
    new_pool = {"version": pool["version"] + 1, "updated_at": summ["finished_at"], "batch": batch, "members": members,
                "retired": [*pool.get("retired", []), *retired]}
    events = ([{"event": "admit", "batch": batch, "at": today, "key": m["key"]} for m in admitted] +
              [{"event": "retire", "batch": batch, "at": today, "key": m["key"]} for m in retired])
    write_pool(new_pool, events)
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    rels = [p.relative_to(ROOT).as_posix() for p in (POOL, POOL_HISTORY, summary_path)]
    for cmd in (["git", "add", "--", *rels], ["git", "commit", "-m", f"Discovery batch {batch}", "--", *rels],
                ["git", "push", "origin", "HEAD"]):
        if subprocess.run(cmd, cwd=ROOT).returncode != 0:
            raise RuntimeError(f"git 실패: {' '.join(cmd)}")
    return (f"배치 {batch}: 선택 {sum(summ['n_selected'].values())}, 편입 {len(admitted)}, 거절 {len(rejected)}, "
            f"제거 {len(retired)}, 풀 {len(members)}개")


def main() -> None:
    global LOG_FH
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["init-pool", "run"])
    ap.add_argument("--batch-id", default=None)
    ap.add_argument("--no-commit", action="store_true", help="리허설: 풀을 바꾸지 않고 커밋하지 않는다")
    ap.add_argument("--runs", type=int, default=None)
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--control-templates", type=int, default=None)
    ap.add_argument("--redo-control", action="store_true")
    args = ap.parse_args()
    from ..ingest.paths import LOGS
    LOGS.mkdir(parents=True, exist_ok=True)
    LOG_FH = (LOGS / f"discover_{datetime.now():%Y-%m-%d}.log").open("a", encoding="utf-8")
    if args.cmd == "init-pool":
        init_pool()
        return
    from .weekly import notify
    try:
        msg = run_batch(args)
    except Exception as e:                                  # noqa: BLE001
        log(f"실패: {e!r}")
        notify("발굴 배치 실패", f"{e!r}. 로그: {LOGS}")
        sys.exit(1)
    log(msg)
    notify("발굴 배치", msg)


if __name__ == "__main__":
    main()
