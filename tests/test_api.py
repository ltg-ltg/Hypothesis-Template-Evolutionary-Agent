"""UI API: 응답 형태와 404 (실제 artifacts가 없으면 건너뛴다)."""
import pytest
from fastapi.testclient import TestClient

from hte.api import readers as R
from hte.api.app import app

c = TestClient(app)


def test_clean_handles_nan_and_numpy():
    import numpy as np
    assert R.clean({"a": float("nan"), "b": np.float32(1.5), "c": [np.int64(2), float("inf")]}) == {"a": None, "b": 1.5, "c": [2, None]}


def test_runs_and_lineage():
    runs = c.get("/api/runs").json()
    lin = [r for r in runs if r["has_lineage"]]
    if not lin:
        pytest.skip("계보 기록이 있는 실행 없음")
    rid = lin[0]["run_id"]
    d = c.get(f"/api/runs/{rid}/lineage").json()
    ids = {n["id"] for n in d["nodes"]}
    assert d["nodes"] and all(e["source"] in ids and e["target"] in ids for e in d["edges"])
    t = c.get(f"/api/runs/{rid}/templates/{d['nodes'][0]['id']}").json()
    assert t["template"] == d["nodes"][0]["template"]
    tr = c.get(f"/api/runs/{rid}/trials").json()
    bests = [x["best"] for x in tr if x["best"] is not None]
    assert bests == sorted(bests)                                    # 최고값은 줄지 않는다


def test_not_found_and_bad_track():
    assert c.get("/api/runs/__none__/lineage").status_code == 404
    assert c.get("/api/forward/C/records").status_code == 422
    assert c.get("/api/forward/A/records/1999-01-01").status_code == 404


def test_pool_discovery_llm():
    p = c.get("/api/pool").json()
    assert "members" in p and "retired" in p and "history" in p
    b = c.get("/api/discovery/batches").json()
    for row in b[:1]:
        d = c.get(f"/api/discovery/batches/{row['batch']}").json()
        f = d["funnel"]
        assert f["candidates"] >= f["pass_score"] >= f.get("selected", 0) >= f["admitted"]
    assert c.get("/api/discovery/batches/__none__").status_code == 404
    runs = [r["run_id"] for r in c.get("/api/runs").json() if r["llm_calls"]]
    if not runs:
        pytest.skip("LLM 호출 기록 없음")
    calls = c.get(f"/api/runs/{runs[-1]}/llm").json()
    one = c.get(f"/api/runs/{runs[-1]}/llm/0").json()
    assert calls and isinstance(one["messages"], list) and "response" in one
    assert c.get(f"/api/runs/{runs[-1]}/llm/99999").status_code == 404
