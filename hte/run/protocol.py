"""비교 절차의 모든 실행(방식 × 시드)을 돌린다. 이미 끝난 실행(summary 또는 예산을 채운 시행 로그)은 건너뛴다.

    python -m hte.run.protocol --workers 4
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from ..config import ROOT, load_yaml
from ..eval.trials import TRIALS_DIR
from .select import protocol_run_ids

LOG_DIR = ROOT / "artifacts" / "logs"


def command(name: str, run_id: str, seed: int, protocol: dict) -> list[str]:
    m = protocol["methods"][name]
    cmd = [sys.executable, "-m", f"hte.run.{m['runner']}", "--budget", str(protocol["budget"]),
           "--seed", str(seed), "--run-id", run_id]
    for k, v in m.get("args", {}).items():
        cmd += [f"--{k}"] if v in ("", None, True) else [f"--{k}", str(v)]
    return cmd


def done(run_id: str, budget: int) -> bool:
    p = TRIALS_DIR / f"{run_id}.jsonl"
    return p.exists() and sum(1 for _ in p.open(encoding="utf-8")) >= budget


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=None, help="이 방식만 (예: A R)")
    ap.add_argument("--seeds", nargs="*", type=int, default=None, help="추가 시드 (protocol.yaml의 extra_seeds에 적은 것)")
    ap.add_argument("--protocol", default="protocol.yaml", help="protocol_v2.yaml = v2 실행")
    args = ap.parse_args()
    protocol = load_yaml(args.protocol)
    jobs = []
    if args.seeds is not None and not set(args.seeds) <= set(protocol["seeds"]) | set(protocol.get("extra_seeds", [])):
        raise SystemExit("protocol.yaml의 seeds·extra_seeds에 없는 시드다")
    for run_id, name in protocol_run_ids(protocol, args.seeds):
        if args.only and name not in args.only:
            continue
        if done(run_id, protocol["budget"]):
            print(f"{run_id}: 끝남, 건너뛴다")
            continue
        p = TRIALS_DIR / f"{run_id}.jsonl"
        if p.exists():
            raise RuntimeError(f"{run_id}: 중단된 시행 로그가 있다. 확인한 뒤 지우고 다시 실행하라: {p}")
        seed = int(run_id.rsplit("_s", 1)[1])
        jobs.append((run_id, command(name, run_id, seed, protocol)))
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    def run(job):
        run_id, cmd = job
        t0 = time.time()
        with (LOG_DIR / f"{run_id}.log").open("w", encoding="utf-8") as fh:
            rc = subprocess.call(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT,
                                 env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
        print(f"{run_id}: 종료 코드 {rc}, {time.time() - t0:.0f}s", flush=True)
        return rc

    # LLM 실행은 대기 시간이 길어 먼저 시작한다
    jobs.sort(key=lambda j: 0 if "_B_" in f"_{j[0]}" or j[0].startswith("B_") else 1)
    with ThreadPoolExecutor(args.workers) as ex:
        rcs = list(ex.map(run, jobs))
    print("실패:", [j[0] for j, rc in zip(jobs, rcs) if rc != 0] or "없음")


if __name__ == "__main__":
    main()
