"""수집 작업끼리 동시에 돌지 않게 하는 잠금 파일.

dart_daily(예약 작업)와 krx_collect 단독 실행이 같은 잠금을 쓴다. 둘이 겹치면
_calendar.json 같은 공유 파일을 서로 덮어쓴다 (2026-11-16 2017년 16일 누락).

잠금 파일에는 pid를 적는다. 그 pid가 이미 죽었으면 남은 잠금으로 보고 가져온다.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

from .paths import RAW

LOCK = RAW / "_ingest.lock"


class LockHeld(RuntimeError):
    def __init__(self, pid: int):
        super().__init__(f"다른 수집 작업이 실행 중입니다 (pid {pid})")
        self.pid = pid


def pid_alive(pid: int) -> bool:
    import ctypes
    handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
    if not handle:
        return False
    ctypes.windll.kernel32.CloseHandle(handle)
    return True


def _try_create(path: Path) -> bool:
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as fh:
        fh.write(str(os.getpid()))
    return True


@contextmanager
def ingest_lock(path: Path = LOCK):
    """잠금을 잡고 블록을 실행한다. 살아 있는 다른 프로세스가 잡고 있으면 LockHeld."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not _try_create(path):
        try:
            other = int(path.read_text().strip())
        except (ValueError, OSError):
            other = -1
        if other > 0 and other != os.getpid() and pid_alive(other):
            raise LockHeld(other)
        path.unlink(missing_ok=True)          # 죽은 프로세스가 남긴 잠금
        if not _try_create(path):
            raise LockHeld(-1)
    try:
        yield
    finally:
        path.unlink(missing_ok=True)
