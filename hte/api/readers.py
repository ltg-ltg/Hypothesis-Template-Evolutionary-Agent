"""UI용 읽기 함수. artifacts·로그를 읽기만 한다 (쓰기·신호 계산 없음). 파일 수정 시각 기준으로 캐시한다."""
from __future__ import annotations

import json
import math
import subprocess
import time
from functools import lru_cache
from pathlib import Path

import pandas as pd

from ..config import ROOT, data_config

ART = ROOT / "artifacts"
FORWARD = ART / "forward"
RUNS = ART / "runs"
TRIALS = ART / "trials"
SEL_DIRS = [ART / "selections_v2", ART / "selections", ART / "selections_v3"]
TASKS = ("TemplateEvolution-Ingest-Daily", "TemplateEvolution-Weekly", "TemplateEvolution-Discover-Monthly")


def clean(x):
    """JSON 직렬화: NaN·inf → None, numpy·pandas 값 → 파이썬 값."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if hasattr(x, "tolist") and not isinstance(x, (str, bytes)):
        return clean(x.tolist())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, pd.Timestamp):
        return x.isoformat()
    return x


def _mtime(p: Path) -> float:
    return p.stat().st_mtime if p.exists() else 0.0


def read_json(p: Path):
    return _read_json(str(p), _mtime(p))


@lru_cache(maxsize=512)
def _read_json(path: str, mtime: float):
    return json.loads(Path(path).read_text(encoding="utf-8")) if mtime else None


def read_jsonl(p: Path) -> list[dict]:
    return _read_jsonl(str(p), _mtime(p))


@lru_cache(maxsize=64)
def _read_jsonl(path: str, mtime: float) -> list[dict]:
    if not mtime:
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# ---------------------------------------------------------------- 운영 상태
_task_cache: dict = {"at": 0.0, "data": []}


def tasks_status() -> list[dict]:
    """예약 작업 상태 (PowerShell Get-ScheduledTask). 30초 캐시. 이 PC에서만 의미가 있다."""
    if time.time() - _task_cache["at"] < 30:
        return _task_cache["data"]
    ps = ("Get-ScheduledTask -TaskName 'TemplateEvolution-*' | ForEach-Object { $i = $_ | Get-ScheduledTaskInfo; "
          "[pscustomobject]@{name=$_.TaskName; state=[string]$_.State; wake=$_.Settings.WakeToRun; "
          "last=$(if ($i.LastRunTime.Year -gt 2000) { $i.LastRunTime.ToString('s') } else { $null }); "
          "next=$(if ($i.NextRunTime) { $i.NextRunTime.ToString('s') } else { $null }); result=$i.LastTaskResult} } "
          "| ConvertTo-Json -Compress")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], capture_output=True,
                             timeout=20, text=True, encoding="utf-8", errors="replace").stdout.strip()
        data = json.loads(out) if out else []
        data = [data] if isinstance(data, dict) else data
    except Exception as e:                                   # noqa: BLE001
        data = [{"name": "error", "state": repr(e)}]
    for d in data:
        r = d.get("result")
        d["result_text"] = {0: "성공", 267009: "실행 중", 267011: "아직 실행 안 함"}.get(r, None if r is None else f"코드 {r}")
    data.sort(key=lambda d: TASKS.index(d["name"]) if d.get("name") in TASKS else 99)
    _task_cache.update(at=time.time(), data=data)
    return data


def panel_info() -> dict:
    meta = read_json(Path(data_config()["panel_dir"]) / "meta.json") or {}
    return {"end": meta.get("end"), "built_at": meta.get("built_at"), "shape": meta.get("shape")}


def log_tail(prefix: str, n: int = 20) -> dict:
    logs = Path(data_config()["data_root"]) / "logs"
    files = sorted(logs.glob(f"{prefix}_*.log"))
    if not files:
        return {"file": None, "lines": []}
    lines = files[-1].read_text(encoding="utf-8", errors="replace").splitlines()
    return {"file": files[-1].name, "lines": lines[-n:]}


# ---------------------------------------------------------------- 전진 기록
def track_dir(track: str) -> Path:
    return FORWARD if track == "A" else FORWARD / "B"


def records(track: str) -> list[dict]:
    out = []
    for p in sorted(track_dir(track).glob("????-??-??.json")):
        r = read_json(p)
        out.append({k: r.get(k) for k in ("signal_date", "entry_date", "deadline", "status", "n_universe",
                                           "n_valid_signal", "n_holdings", "written_at", "reason")}
                   | {"n_candidates": len(r.get("candidates") or [])})
    return out


def record(track: str, date: str) -> dict | None:
    return read_json(track_dir(track) / f"{date}.json")


def performance(track: str) -> dict:
    d = ART / "forward_perf" / track
    weekly = pd.read_csv(d / "weekly.csv") if (d / "weekly.csv").exists() else pd.DataFrame()
    return clean({"summary": read_json(d / "summary.json") or {}, "weekly": weekly.to_dict("records")})


# ---------------------------------------------------------------- 실행 (에이전트 내부)
def selection_of(run_id: str) -> dict | None:
    for d in SEL_DIRS:
        s = read_json(d / f"{run_id}.json")
        if s:
            return s
    for p in (ART / "discovery").glob(f"*/selections/{run_id}.json"):
        return read_json(p)
    return None


def runs() -> list[dict]:
    out = []
    for p in sorted(RUNS.glob("*/summary.json")):
        s = read_json(p) or {}
        sel = selection_of(p.parent.name)
        out.append({"run_id": p.parent.name, "method": s.get("method"), "model": s.get("model"), "seed": s.get("seed"),
                    "budget": s.get("budget"), "rounds": s.get("rounds"), "best_fitness": s.get("best_fitness"),
                    "seconds": s.get("seconds_total"), "llm_cost": (s.get("llm") or {}).get("cost"),
                    "llm_calls": (s.get("llm") or {}).get("calls"),
                    "n_selected": sel.get("n_selected") if sel else None,
                    "has_lineage": _has_lineage(str(p.parent / "templates.parquet"), _mtime(p.parent / "templates.parquet"))
                    if (p.parent / "templates.parquet").exists() else False})
    return clean(out)


@lru_cache(maxsize=32)
def _templates(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_parquet(path)


def templates(run_id: str) -> pd.DataFrame:
    p = RUNS / run_id / "templates.parquet"
    if not p.exists():
        raise FileNotFoundError(run_id)
    return _templates(str(p), _mtime(p))


def _status_by_template(run_id: str) -> dict[str, str]:
    sel = selection_of(run_id)
    out: dict[str, str] = {}
    for c in (sel or {}).get("candidates", []):
        t = c.get("template")
        if t and (t not in out or c["status"] == "selected"):
            out[t] = c["status"]
    return out


def _get(row: dict, k: str, default=None):
    v = row.get(k, default)
    return default if v is None or (isinstance(v, float) and math.isnan(v)) else v


def lineage(run_id: str) -> dict:
    """계보 노드·간선. v2 실행은 id·parents·op·round가 있다. 예전 방식 실행은 없으면 순서·init으로 채운다."""
    t = templates(run_id)
    status = _status_by_template(run_id)
    nodes, edges = [], []
    for i, row in enumerate(t.to_dict("records")):
        nid = int(_get(row, "id", i))
        tmpl = _get(row, "template", _get(row, "structure_key", ""))
        nodes.append({"id": nid, "round": int(_get(row, "round", 0)), "op": _get(row, "op", "init"), "template": tmpl,
                      "score": _get(row, "score"), "t_raw": _get(row, "t_raw"), "t_resid": _get(row, "t_resid"),
                      "flipped": bool(_get(row, "flipped", False)), "active": _get(row, "active"),
                      "lineage": _get(row, "lineage"), "selection": status.get(tmpl)})
        parents = row.get("parents")
        for par in (list(parents) if parents is not None and not isinstance(parents, float) else []):
            edges.append({"source": int(par), "target": nid})
    s = read_json(RUNS / run_id / "summary.json") or {}
    return clean({"run_id": run_id, "gate_t": s.get("gate_t"), "nodes": nodes, "edges": edges})


@lru_cache(maxsize=512)
def _has_lineage(path: str, mtime: float) -> bool:
    import pyarrow.parquet as pq
    return "parents" in pq.read_schema(path).names


def trials(run_id: str) -> list[dict]:
    rows = read_jsonl(TRIALS / f"{run_id}.jsonl")
    out, best = [], -math.inf
    for r in rows:
        sc = r.get("score")
        if sc is not None and isinstance(sc, (int, float)) and math.isfinite(sc):
            best = max(best, sc)
        out.append({"trial": r.get("trial"), "round": r.get("round"), "op": r.get("op"), "score": sc,
                    "best": best if math.isfinite(best) else None, "fill_kind": r.get("fill_kind")})
    return clean(out)


def diversity(run_id: str) -> list[dict]:
    return clean(read_jsonl(RUNS / run_id / "diversity.jsonl"))


def template_detail(run_id: str, tid: int) -> dict | None:
    t = templates(run_id)
    row = t[t["id"] == tid] if "id" in t else t.iloc[[tid]] if 0 <= tid < len(t) else t.iloc[0:0]
    if row.empty:
        return None
    d = row.iloc[0].to_dict()
    for k in ("fills", "yearly", "bandit"):
        if isinstance(d.get(k), str):
            try:
                d[k] = json.loads(d[k])
            except ValueError:
                pass
    d["selection"] = _status_by_template(run_id).get(d.get("template"))
    d["llm_call"] = template_calls(run_id).get(int(d.get("id", tid)))
    return clean(d)


# ---------------------------------------------------------------- 2차: 후보 풀
def pool() -> dict:
    p = read_json(FORWARD / "pool_B.json") or {"members": [], "retired": []}
    return clean({**p, "retired": p.get("retired", []), "history": read_jsonl(FORWARD / "pool_B_history.jsonl")})


# ---------------------------------------------------------------- 2차: 발굴 배치
DISC_WORK = ART / "discovery"
DISC_SUMMARY = FORWARD / "discovery"


def _batch_summary(batch: str) -> tuple[dict | None, str]:
    s = read_json(DISC_SUMMARY / f"{batch}.json")
    if s:
        return s, "real"
    s = read_json(DISC_WORK / batch / "summary_dry.json")
    return (s, "rehearsal") if s else (None, "incomplete")


def batches() -> list[dict]:
    ids = {p.stem for p in DISC_SUMMARY.glob("*.json")} | {p.name for p in DISC_WORK.glob("*") if p.is_dir()}
    out = []
    for b in sorted(ids, reverse=True):
        s, kind = _batch_summary(b)
        s = s or {}
        out.append({"batch": b, "kind": kind, "as_of": s.get("as_of"), "runs": len(s.get("runs_ok", [])),
                    "runs_failed": len(s.get("runs_failed", [])),
                    "n_selected": sum((s.get("n_selected") or {}).values()), "admitted": len(s.get("admitted", [])),
                    "rejected": len(s.get("rejected", [])), "retired": len(s.get("retired", [])),
                    "pool_after": s.get("pool_after"), "llm_cost_usd": s.get("llm_cost_usd"),
                    "finished_at": s.get("finished_at")})
    return clean(out)


FUNNEL_FAIL = ["fail_t", "fail_coverage", "fail_sign", "fail_novelty", "dup_corr", "pass_not_top_k", "freeform_cap"]


def batch_detail(batch: str) -> dict | None:
    s, kind = _batch_summary(batch)
    sel_dir = DISC_WORK / batch / "selections"
    if s is None and not sel_dir.exists():
        return None
    s = s or {}
    runs_out, cands = [], []
    agg = {"trials": 0, "candidates": 0, "pass_score": 0, **{k: 0 for k in FUNNEL_FAIL}, "selected": 0}
    for p in sorted(sel_dir.glob("*.json")):
        sel = read_json(p)
        st = {}
        for c in sel["candidates"]:
            st[c["status"]] = st.get(c["status"], 0) + 1
            cands.append({"run_id": sel["run_id"], "candidate_id": c.get("candidate_id"), "template": c.get("template"),
                          "score": c.get("score"), "t_combined": c.get("t_combined"), "resid_t": c.get("resid_t"),
                          "status": c["status"]})
        summ = read_json(RUNS / sel["run_id"] / "summary.json") or {}
        runs_out.append({"run_id": sel["run_id"], "trials": sel["n_trials"], "candidates": sel["n_candidates"],
                         "pass_score": sel["n_pass_score"], "selected": sel["n_selected"], "threshold": sel["threshold"],
                         "statuses": st, "llm_cost": (summ.get("llm") or {}).get("cost"), "seconds": summ.get("seconds_total")})
        agg["trials"] += sel["n_trials"]
        agg["candidates"] += sel["n_candidates"]
        agg["pass_score"] += sel["n_pass_score"]
        for k, v in st.items():
            agg[k] = agg.get(k, 0) + v
    rej = s.get("rejected", [])
    agg["admission_dup_active"] = sum(1 for r in rej if r.get("dup_of_status", "active") == "active")
    agg["admission_dup_retired"] = sum(1 for r in rej if r.get("dup_of_status") == "retired")
    agg["admitted"] = len(s.get("admitted", []))
    return clean({"batch": batch, "kind": kind, "summary": s, "funnel": agg, "runs": runs_out, "candidates": cands})


# ---------------------------------------------------------------- 2차: LLM 호출
LLM_DIR = ART / "llm_calls"


def _messages(m):
    if isinstance(m, list):
        return m
    import ast
    try:
        return ast.literal_eval(m)
    except (ValueError, SyntaxError):
        return [{"role": "raw", "content": str(m)}]


def _norm(s: str) -> str:
    import re
    return re.sub(r"\s+", "", s or "")


def template_calls(run_id: str) -> dict[int, int]:
    """템플릿 id → 그 수식이 원문에 처음 나온 LLM 응답 번호 (추정 연결: 호출 기록에 템플릿 id가 없다)."""
    calls = read_jsonl(LLM_DIR / f"{run_id}.jsonl")
    try:
        t = templates(run_id)
    except FileNotFoundError:
        return {}
    resp = [_norm(str(c.get("response"))) for c in calls]
    out = {}
    for i, row in enumerate(t.to_dict("records")):
        key = _norm(row.get("template") or "")
        hit = next((j for j, r in enumerate(resp) if key and key in r), None)
        if hit is not None:
            out[int(row.get("id", i))] = hit
    return out


def llm_calls(run_id: str) -> list[dict]:
    calls = read_jsonl(LLM_DIR / f"{run_id}.jsonl")
    linked: dict[int, list[int]] = {}
    for tid, j in template_calls(run_id).items():
        linked.setdefault(j, []).append(tid)
    return clean([{"idx": j, **{k: c.get(k) for k in ("at", "tag", "model", "provider", "temperature", "prompt_tokens",
                                                      "completion_tokens", "reasoning_tokens", "cost", "seconds",
                                                      "finish_reason")},
                   "templates": sorted(linked.get(j, []))} for j, c in enumerate(calls)])


def llm_call(run_id: str, idx: int) -> dict | None:
    calls = read_jsonl(LLM_DIR / f"{run_id}.jsonl")
    if not 0 <= idx < len(calls):
        return None
    c = calls[idx]
    return clean({**{k: v for k, v in c.items() if k not in ("messages",)}, "idx": idx,
                  "messages": _messages(c.get("messages"))})
