"""진단과 반성 메모리 (D 이후).

- classify: 수치로 실패 유형을 판정한다 (config/diagnostics.yaml). LLM의 인상으로 정하지 않는다.
- diagnosis_text: 변이 프롬프트에 넣는 진단 표
- ReflectionMemory: 평가할 때마다 실패 기록을 쌓고, 유형별 건수와 최근 사례를 프롬프트에 보여 준다
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from ..config import load_yaml
from ..eval.metrics import signal_corr

FAILURE_KO = {
    "pass": "통과", "sign_mismatch": "방향 반대", "no_effect": "효과 없음", "high_turnover": "회전율 과다(비용에 잠식)",
    "overfit": "학습→검증 하락", "slot_unstable": "슬롯 값에 민감", "high_corr": "기존 신호와 중복", "weak": "약함(기준 미달)",
    "known_factor": "알려진 팩터의 재발견",
}
FAILURE_HINT = {
    "sign_mismatch": "가설의 방향이나 메커니즘을 다시 검토하거나 버린다",
    "no_effect": "다른 정보 유형·메커니즘의 가설로 바꾼다",
    "high_turnover": "구조에 평활화(ts_decay·ts_mean)나 더 긴 윈도우를 넣어 회전율을 낮춘다",
    "overfit": "구조를 단순화한다 (노드·슬롯을 줄인다)",
    "slot_unstable": "슬롯 허용 목록을 줄이거나 바꾼다",
    "high_corr": "다른 카테고리·정보 유형으로 간다",
    "weak": "효과가 약하다. 결합(다른 특성과 곱하거나 더하기)이나 조건을 더하는 것을 검토한다",
    "known_factor": ("성과의 대부분이 알려진 팩터(소형주·비유동성·이익수익률·장부가/시총·저변동성·모멘텀·단기 반전)에서 온다. "
                     "그 노출로 설명되지 않는 정보(다른 정보 유형·조건·상호작용)를 더하거나 바꾼다"),
    "pass": "",
}


def _f(x, default=np.nan) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return v if np.isfinite(v) else default


class Diagnoser:
    def __init__(self, threshold: float, min_t: float):
        cfg = load_yaml("diagnostics.yaml")
        self.ft = cfg["failure_types"]
        self.recent = cfg["memory"]["recent"]
        self.version = cfg["version"]
        self.threshold, self.min_t = threshold, min_t

    def classify(self, r: dict, max_corr: float) -> str:
        ft = self.ft
        sc, t = _f(r.get("score")), _f(r.get("t_median"))
        if sc >= self.threshold and t >= self.min_t:
            return "pass"
        ic_tr, ic_va = _f(r.get("ic_train")), _f(r.get("ic_valid"))
        irg_tr, irg_va = _f(r.get("ir_gross_train")), _f(r.get("ir_gross_valid"))
        irn_tr, irn_va = _f(r.get("ir_net_train")), _f(r.get("ir_net_valid"))
        if ic_tr < ft["sign_mismatch"]["ic_train_below"]:
            return "sign_mismatch"
        c = ft["no_effect"]
        if (abs(_f(ic_tr, 0)) < c["abs_ic_below"] and abs(_f(ic_va, 0)) < c["abs_ic_below"]
                and abs(_f(irg_tr, 0)) < c["abs_ir_gross_below"] and abs(_f(irg_va, 0)) < c["abs_ir_gross_below"]):
            return "no_effect"
        c = ft["high_turnover"]
        if irg_tr > c["ir_gross_above"] and irn_tr < c["ir_net_below"] and _f(r.get("turnover_valid"), 0) > c["turnover_above"]:
            return "high_turnover"
        c = ft["overfit"]
        if irn_tr > c["ir_train_above"] and irn_tr - irn_va > c["drop_above"]:
            return "overfit"
        if _f(r.get("score_spread"), 0) > ft["slot_unstable"]["score_spread_above"]:
            return "slot_unstable"
        if max_corr > ft["high_corr"]["corr_above"]:
            return "high_corr"
        return "weak"


def most_similar(ranks: np.ndarray, pool: list[dict], exclude: int | None = None) -> tuple[float, dict | None]:
    best, who = 0.0, None
    for p in pool:
        if p["id"] == exclude or p.get("reb_ranks") is None:
            continue
        c = abs(signal_corr(ranks, p["reb_ranks"]))
        if np.isfinite(c) and c > best:
            best, who = c, p
    return best, who


def _num(x, fmt="{:+.2f}") -> str:
    v = _f(x)
    return "–" if not np.isfinite(v) else fmt.format(v)


def diagnosis_text(ind: dict) -> str:
    """개체 하나의 진단 표 (변이·교차 프롬프트용)."""
    h = ind["hypothesis"]
    lines = [f"가설: {h.brief()}", f"  메커니즘: {h.mechanism}",
             f"템플릿: {ind['template'].text} | {ind['slots_text']}",
             (ind["fitness_text"] if ind.get("fitness_text") else f"점수 {_num(ind['score'])} (K번 채운 중앙값)")
             + f", 실패 유형: {FAILURE_KO[ind['failure']]}"
             + (f" → 권장: {FAILURE_HINT[ind['failure']]}" if FAILURE_HINT.get(ind["failure"]) else ""),
             "             학습      검증",
             f"  IR 비용 전  {_num(ind.get('ir_gross_train')):>6}  {_num(ind.get('ir_gross_valid')):>6}",
             f"  IR 비용 후  {_num(ind.get('ir_net_train')):>6}  {_num(ind.get('ir_net_valid')):>6}",
             f"  RankIC     {_num(ind.get('ic_train'), '{:+.3f}'):>6}  {_num(ind.get('ic_valid'), '{:+.3f}'):>6}  "
             f"(방향 적용 후. 음수면 가설과 반대)",
             f"  회전율(편도/주) 학습 {_num(ind.get('turnover_train'), '{:.2f}')} 검증 {_num(ind.get('turnover_valid'), '{:.2f}')}, "
             f"검증 연 비용 {_num(ind.get('cost_valid'), '{:.3f}')}, 학습+검증 t {_num(ind.get('t_median'))}"]
    yearly = ind.get("yearly") or {}
    if yearly:
        lines.append("  연도별 순초과수익(기준 채우기): " + ", ".join(f"{y} {v:+.1%}" for y, v in sorted(yearly.items())))
    fills = ind.get("fills") or []
    if fills:
        lines.append("  채우기별: " + "; ".join(
            f"{','.join(f'{k}={v}' for k, v in f['fill'].items())} → {_num(f['score'])}" for f in fills))
    if ind.get("similar") is not None:
        s = ind["similar"]
        lines.append(f"  가장 비슷한 기존 신호: 상관 {ind['max_corr']:.2f} | {s['template'].text} ({s['hypothesis'].category})")
    return "\n".join(lines)


@dataclass
class ReflectionMemory:
    recent_n: int = 12
    records: list[dict] = field(default_factory=list)

    def add(self, ind: dict) -> None:
        h = ind["hypothesis"]
        self.records.append({"failure": ind["failure"], "category": h.category, "op": ind["op"],
                             "text": f"[{FAILURE_KO[ind['failure']]}] {h.category}/{h.direction}/{h.horizon} "
                                     f"{ind['template'].text} | 점수 {_num(ind['score'])}, 학습 IR {_num(ind.get('ir_net_train'))}, "
                                     f"검증 IR {_num(ind.get('ir_net_valid'))}, 회전율 {_num(ind.get('turnover_valid'), '{:.2f}')}"})

    def text(self) -> str:
        if not self.records:
            return "반성 메모리: 아직 기록이 없다."
        cnt = Counter(r["failure"] for r in self.records)
        by_cat = Counter((r["category"], r["failure"]) for r in self.records)
        cats = sorted({r["category"] for r in self.records})
        cat_line = "; ".join(f"{c}: " + ", ".join(f"{FAILURE_KO[f]} {n}" for (cc, f), n in by_cat.items() if cc == c)
                             for c in cats)
        return "\n".join(["반성 메모리 (같은 실패를 반복하지 말 것)",
                          "  실패 유형별 건수: " + ", ".join(f"{FAILURE_KO[k]} {v}" for k, v in cnt.most_common()),
                          "  카테고리별: " + cat_line, "  최근 기록:",
                          *(f"  - {r['text']}" for r in self.records[-self.recent_n:])])
