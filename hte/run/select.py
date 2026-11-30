"""실행별 최종 후보 선택 (학습·검증만). 결과를 동결해 artifacts/selections/{run_id}.json에 쓴다.

    python -m hte.run.select --runs A_s0 B_q_s0 ...       # 실행 id (방식은 id 앞부분 또는 시행 로그의 method)
    python -m hte.run.select --protocol-runs               # protocol.yaml의 모든 방식 × 시드
    python -m hte.run.select --protocol protocol_v2.yaml --runs ...   # v2 규칙 (새로움 관문) → artifacts/selections_v2/
"""
from __future__ import annotations

import argparse
import json

from ..config import ROOT, load_yaml
from ..data.panels import Panels
from ..eval.metrics import EvalData
from ..eval.selection import _json_default, freeze, load_trials, select_run
from ..expr.evaluate import Evaluator
from ..expr.grammar import Grammar

SEL_DIR = ROOT / "artifacts" / "selections"


def protocol_run_ids(protocol: dict, seeds: list[int] | None = None) -> list[tuple[str, str]]:
    out = []
    for name, m in protocol["methods"].items():
        for s in (protocol["seeds"] if seeds is None else seeds):
            out.append((f"{name}_p{protocol['version']}_s{s + m.get('seed_offset', 0)}", name))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--protocol-runs", action="store_true")
    ap.add_argument("--force", action="store_true", help="이미 동결한 선택을 다시 만든다 (테스트를 열기 전에만)")
    ap.add_argument("--protocol", default="protocol.yaml")
    ap.add_argument("--sel-dir", default=None, help="출력 폴더 (기본: artifacts/selections_v{버전}). hte.run.discover가 배치 폴더를 준다")
    args = ap.parse_args()
    protocol = load_yaml(args.protocol)
    runs = protocol_run_ids(protocol) if args.protocol_runs else \
        [(r, load_trials(r)["method"].iloc[0]) for r in args.runs]
    g, panels = Grammar(), Panels.load()
    data = EvalData.build(panels)                       # 탐색 모드: 테스트 행 없음
    ev = Evaluator.from_panels(g, panels, rows=data.rows)
    novelty = None
    sel_dir = SEL_DIR
    if protocol["version"] >= 2:
        from ..eval.novelty import FactorLibrary
        novelty = FactorLibrary(g, ev, data, load_yaml(protocol["selection"]["novelty"]))
        sel_dir = SEL_DIR.parent / f"selections_v{protocol['version']}"
    if args.sel_dir:
        from pathlib import Path
        sel_dir = Path(args.sel_dir)
    sel_dir.mkdir(parents=True, exist_ok=True)
    opened = (ROOT / "artifacts" / "test_access.jsonl").exists() and not args.sel_dir
    for run_id, method in runs:
        path = sel_dir / f"{run_id}.json"
        if path.exists() and not args.force:
            print(f"{run_id}: 이미 동결됨, 건너뛴다")
            continue
        if path.exists() and opened:
            raise RuntimeError("테스트를 연 뒤에는 선택을 다시 만들 수 없다")
        print(f"== {run_id} ({method})")
        sel = freeze(select_run(run_id, method, g, ev, data, protocol, novelty=novelty))
        path.write_text(json.dumps(sel, ensure_ascii=False, indent=1, default=_json_default), encoding="utf-8")
        print(f"   기준 {sel['threshold']:.3f} (q={sel['threshold_quantile']}), 후보 {sel['n_candidates']}, "
              f"점수 통과 {sel['n_pass_score']}, 선택 {sel['n_selected']} → {path.name}")


if __name__ == "__main__":
    main()
