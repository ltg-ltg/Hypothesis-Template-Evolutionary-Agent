"""에이전트·운영 시각화 UI의 API (읽기 전용). docs/ui.md

    python -m hte.api                  # http://127.0.0.1:8765  (ui/dist가 있으면 화면도 서빙)
    cd ui && npm run dev               # 개발: http://127.0.0.1:5173 (/api는 8765로 프록시)
"""
from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from ..config import ROOT
from . import readers as R

Track = Literal["A", "B"]
app = FastAPI(title="Template Evolution Agent UI", version="1.0")


@app.get("/api/status")
def status() -> dict:
    perf = {t: R.performance(t)["summary"] for t in ("A", "B")}
    recs = {t: R.records(t)[-1:] for t in ("A", "B")}
    return R.clean({"tasks": R.tasks_status(), "panel": R.panel_info(), "performance": perf,
                    "latest_records": {t: (r[0] if r else None) for t, r in recs.items()},
                    "logs": {k: R.log_tail(k, 8) for k in ("weekly", "daily", "discover")}})


@app.get("/api/forward/{track}/records")
def forward_records(track: Track) -> list[dict]:
    return R.clean(R.records(track))


@app.get("/api/forward/{track}/records/{date}")
def forward_record(track: Track, date: str) -> dict:
    r = R.record(track, date)
    if r is None:
        raise HTTPException(404, "기록 없음")
    return R.clean(r)


@app.get("/api/forward/{track}/performance")
def forward_performance(track: Track) -> dict:
    return R.performance(track)


@app.get("/api/runs")
def runs() -> list[dict]:
    return R.runs()


def _run_or_404(fn, *a):
    try:
        out = fn(*a)
    except FileNotFoundError:
        raise HTTPException(404, "실행 기록 없음")
    if out is None:
        raise HTTPException(404, "없음")
    return out


@app.get("/api/runs/{run_id}/lineage")
def run_lineage(run_id: str) -> dict:
    return _run_or_404(R.lineage, run_id)


@app.get("/api/runs/{run_id}/trials")
def run_trials(run_id: str) -> list[dict]:
    return R.trials(run_id)


@app.get("/api/runs/{run_id}/diversity")
def run_diversity(run_id: str) -> list[dict]:
    return R.diversity(run_id)


@app.get("/api/runs/{run_id}/templates/{tid}")
def run_template(run_id: str, tid: int) -> dict:
    return _run_or_404(R.template_detail, run_id, tid)


@app.get("/api/pool")
def pool() -> dict:
    return R.pool()


@app.get("/api/discovery/batches")
def discovery_batches() -> list[dict]:
    return R.batches()


@app.get("/api/discovery/batches/{batch}")
def discovery_batch(batch: str) -> dict:
    return _run_or_404(R.batch_detail, batch)


@app.get("/api/runs/{run_id}/llm")
def run_llm_calls(run_id: str) -> list[dict]:
    return R.llm_calls(run_id)


@app.get("/api/runs/{run_id}/llm/{idx}")
def run_llm_call(run_id: str, idx: int) -> dict:
    return _run_or_404(R.llm_call, run_id, idx)


DIST = ROOT / "ui" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        f = DIST / path
        return FileResponse(f if path and f.is_file() else DIST / "index.html")
