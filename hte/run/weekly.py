"""주간 운영 실행 (docs/roadmap.md 1단계 운영 결정 5): 수집 → 패널 재빌드 → 전진 기록 → 커밋·푸시.

    python -m hte.run.weekly                       # 일요일 저녁 실행. 신호일 = 패널 마지막 날
    python -m hte.run.weekly --skip-ingest         # 수집은 이미 했을 때
    python -m hte.run.weekly --confirm-holiday 20261225

- 신호일 점검(그 주 마지막 거래일, 빠진 평일)에 걸리면 기록하지 않고 멈춘다. 고친 뒤 다시 실행한다.
  마감(진입일 09:00 KST)까지 못 고치면 `python -m hte.run.infer missed --date D --reason ...`로 남긴다.
- 커밋 대상은 artifacts/forward/의 새 기록 하나뿐이다. 다른 변경은 건드리지 않는다.
"""
from __future__ import annotations

import argparse
import subprocess
import sys

from ..config import ROOT


def run(cmd: list[str], check: bool = True) -> int:
    print("$", " ".join(cmd), flush=True)
    rc = subprocess.run(cmd, cwd=ROOT).returncode
    if check and rc != 0:
        raise SystemExit(f"실패 (exit {rc}): {' '.join(cmd)}")
    return rc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-ingest", action="store_true")
    ap.add_argument("--confirm-holiday", nargs="*", default=[])
    ap.add_argument("--no-push", action="store_true")
    args = ap.parse_args()
    py = sys.executable
    if not args.skip_ingest:
        if run([py, "-m", "hte.ingest.daily"], check=False) != 0:
            raise SystemExit("수집 실패. 로그: {data_root}/logs/daily_{오늘}.log")
    run([py, "-m", "hte.data.build"])

    from ..data.panels import Panels
    d = str(Panels.load().dates[-1].date())
    cmd = [py, "-m", "hte.run.infer", "record", "--date", d]
    if args.confirm_holiday:
        cmd += ["--confirm-holiday", *args.confirm_holiday]
    run(cmd)

    rel = f"artifacts/forward/{d}.json"
    run(["git", "add", "--", rel])
    run(["git", "commit", "-m", f"Forward record {d}", "--", rel])
    if not args.no_push:
        run(["git", "push", "origin", "HEAD"])
    print(f"완료: {rel}")


if __name__ == "__main__":
    main()
