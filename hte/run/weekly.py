"""주간 운영 실행 (docs/roadmap.md 1단계 운영 결정 5): 수집 → 패널 재빌드 → 전진 기록 → 커밋·푸시.

    python -m hte.run.weekly                  # 작업 스케줄러: 일요일 20:00, 월요일 07:00(재시도)
    python -m hte.run.weekly --dry-run        # 리허설: 기록을 쓰지 않고, 푸시는 git push --dry-run으로 인증만 확인
    python -m hte.run.weekly --skip-ingest --confirm-holiday 20261225

- 신호일 = 재빌드한 패널의 마지막 날. 그 날의 기록이 이미 있으면 아무것도 하지 않고 끝난다 (월요일 재시도용).
- 신호일 점검(그 주 마지막 거래일, 빠진 평일, 휴장 확인)에 걸리거나 어느 단계든 실패하면 윈도우 알림을 띄우고 끝낸다.
  마감(진입일 09:00 KST)까지 못 고치면 `python -m hte.run.infer missed --date D --reason ...`로 남긴다.
- 커밋 대상은 artifacts/forward/의 새 기록 하나뿐이다.
- 끝에 전진 성과 집계(hte.run.forward_perf)를 돌려 로그에 남긴다 (실패해도 기록에는 영향 없음).
- 로그: {data_root}/logs/weekly_{날짜}.log (pythonw로 돌면 표준 출력이 없으므로 모든 출력을 파일에 쓴다).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime

from ..config import ROOT

LOG_FH = None
WARNINGS: list[str] = []


def log(msg: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    if LOG_FH is not None:
        LOG_FH.write(line + "\n")
        LOG_FH.flush()
    if sys.stdout is not None:
        print(line, flush=True)


def run(cmd: list[str]) -> int:
    log("$ " + " ".join(cmd))
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    p = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, encoding="utf-8", errors="replace")
    for line in p.stdout.splitlines():
        log("  " + line)
    return p.returncode


def notify(title: str, body: str) -> None:
    """윈도우 알림 (실패해도 실행 결과에는 영향 없음)."""
    t, b = title.replace("'", "''"), body.replace("'", "''")[:240]
    ps = ("[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null;"
          "$x = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent("
          "[Windows.UI.Notifications.ToastTemplateType]::ToastText02);"
          f"$n = $x.GetElementsByTagName('text'); $n.Item(0).AppendChild($x.CreateTextNode('{t}')) | Out-Null;"
          f"$n.Item(1).AppendChild($x.CreateTextNode('{b}')) | Out-Null;"
          "$a = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe';"
          "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($a).Show("
          "[Windows.UI.Notifications.ToastNotification]::new($x))")
    try:
        subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], timeout=30,
                       capture_output=True)
    except Exception as e:                                # noqa: BLE001
        log(f"알림 실패: {e!r}")


class Fail(RuntimeError):
    pass


def step(cmd: list[str], what: str) -> None:
    if run(cmd) != 0:
        raise Fail(what)


def weekly(args) -> str:
    py = sys.executable
    if py.lower().endswith("pythonw.exe"):
        py = py[:-len("pythonw.exe")] + "python.exe"       # 하위 단계 출력을 받기 위해 콘솔 python으로
    if not args.skip_ingest:
        step([py, "-m", "hte.ingest.daily"], "수집 실패 (logs/daily_*.log 확인)")
    step([py, "-m", "hte.data.build"], "패널 빌드 실패")

    from ..data.panels import Panels
    from .discover import POOL
    from .infer import record_path
    d = str(Panels.load().dates[-1].date())
    tracks = ["A"] + (["B"] if POOL.exists() else [])       # B: 꾸준한 발굴 풀 (hte.run.discover)
    todo = [t for t in tracks if not record_path(d, t).exists()]
    if not todo and not args.dry_run:
        return f"신호일 {d}: 이미 기록이 있다. 할 일 없음"
    extra = ["--confirm-holiday", *args.confirm_holiday] if args.confirm_holiday else []
    if args.dry_run:
        for t in tracks:
            step([py, "-m", "hte.run.infer", "signal", "--date", d, "--track", t, *extra], f"트랙 {t} 신호일 {d} 점검 실패")
        step(["git", "push", "--dry-run", "origin", "HEAD"], "git push 인증 실패")
        return f"리허설 통과: 신호일 {d}, 트랙 {'·'.join(tracks)} (기록·커밋 안 함)"
    for t in todo:
        if run([py, "-m", "hte.run.infer", "record", "--date", d, "--track", t, *extra]) != 0:
            if t == "A":
                raise Fail(f"트랙 A 신호일 {d} 기록 실패")
            WARNINGS.append(f"트랙 B 신호일 {d} 기록 실패 (트랙 A는 계속)")
    rels = [record_path(d, t).relative_to(ROOT).as_posix() for t in todo if record_path(d, t).exists()]
    step(["git", "add", "--", *rels], "git add 실패")
    step(["git", "commit", "-m", f"Forward record {d} ({', '.join(t for t in todo if record_path(d, t).exists())})",
          "--", *rels], "git commit 실패")
    if not args.no_push:
        step(["git", "push", "origin", "HEAD"], "git push 실패: 마감 전에 직접 푸시해야 한다")
    return f"완료: {', '.join(rels)}"


def main() -> None:
    global LOG_FH
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-ingest", action="store_true")
    ap.add_argument("--confirm-holiday", nargs="*", default=[])
    ap.add_argument("--no-push", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--notify-success", action="store_true", help="성공해도 알림을 띄운다")
    args = ap.parse_args()
    from ..ingest.paths import LOGS
    LOGS.mkdir(parents=True, exist_ok=True)
    LOG_FH = (LOGS / f"weekly_{datetime.now():%Y-%m-%d}.log").open("a", encoding="utf-8")
    log(f"시작 {'(리허설)' if args.dry_run else ''}")
    try:
        msg = weekly(args)
    except Fail as e:
        log(f"실패: {e}")
        notify("전진 기록 실패", f"{e}. 로그: {LOGS}")
        sys.exit(1)
    except Exception as e:                                # noqa: BLE001
        log(f"예외: {e!r}")
        notify("전진 기록 예외", f"{e!r}. 로그: {LOGS}")
        sys.exit(1)
    log(msg)
    if not args.dry_run:                                  # 전진 성과 집계 (실패해도 기록에는 영향 없음)
        py = sys.executable.replace("pythonw.exe", "python.exe")
        for t in ("A", "B"):
            if run([py, "-m", "hte.run.forward_perf", "--track", t]) != 0:
                log(f"트랙 {t} 전진 성과 집계 실패 (기록은 정상)")
    if WARNINGS:
        log("경고: " + "; ".join(WARNINGS))
        notify("전진 기록 경고", "; ".join(WARNINGS))
    if args.notify_success or args.dry_run:
        notify("전진 기록", msg)


if __name__ == "__main__":
    main()
