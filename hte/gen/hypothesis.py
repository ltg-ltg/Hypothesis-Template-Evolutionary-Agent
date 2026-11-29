"""방식 C: 가설 → 템플릿. B에 가설 단계만 더한다 (피드백은 B처럼 점수뿐).

한 라운드
1. 가설 생성: 가설 n개 (주장, 메커니즘, 카테고리, 정보 유형, 기대 방향, 시간 척도). 초기 라운드는 코드가
   카테고리를 나눠 준다 (쏠림 방지). 정보 유형은 개념 수준이고 필드 이름은 정하지 않는다.
2. 번역: 가설마다 템플릿 m개. 템플릿은 가설이 말하는 "특성의 크기"를 잰다 (클수록 그 특성이 강하다).
   기대 방향은 코드가 신호에 곱한다 (부호 일치 검사를 위해).
   코드 검사: 필드 슬롯은 가설의 정보 유형 안에서만, 윈도우 슬롯이 있으면 하나 이상은 가설의 시간 척도 값을 포함.
   문법·규칙 오류는 되돌려 고치게 한다.
3. 정합성 채점: LLM이 (가설, 템플릿) 쌍마다 1~5점. min_fidelity 미만은 평가하지 않는다 (예산을 쓰지 않는다).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

from ..config import load_yaml
from ..eval.template_eval import check_fill_space
from ..expr.grammar import Grammar, Template
from ..expr.nodes import ExprError
from ..llm.client import LLM
from .prompts import ORIENT_HYP, SLOT_SCHEMA, TEMPLATE_RULES, grammar_spec, slots_from_llm, slots_to_text

INFO_DESC = {
    "price": "주가 수준·경로 (수정주가: 시가·고가·저가·종가·VWAP)", "return": "일간 수익률",
    "price_level": "원주가 수준 (저가주 여부)", "volume": "거래량 (주식 수)", "liquidity": "거래대금 (원)",
    "size": "시가총액", "share_count": "상장주식 수 (증자·감자·자사주)",
    "balance": "재무상태표 잔액 (자산·부채·자본·현금·재고·매출채권·유형자산)",
    "earnings": "손익 (매출·매출총이익·영업이익·순이익, 최근 4분기 합)", "expense": "판관비 (최근 4분기 합)",
    "cashflow": "현금흐름 (영업현금흐름·설비투자·배당, 최근 4분기 합)",
    "growth": "전년 동기 대비 증가율 (매출·영업이익·순이익·자산·자본)",
}
HORIZON_DESC = {"short": "단기 (수일)", "mid": "중기 (수주~수개월)", "long": "장기 (반년~1년)"}

SYSTEM_HYP = """너는 한국 주식(코스피·코스닥) 횡단면 수익률을 설명하는 경제적 가설을 세운다.
매매 조건: 매주 신호 상위 20% 종목을 동일가중으로 사서 1주 보유 (롱온리), 왕복 거래비용 약 0.4%.
그래서 회전율이 너무 높은 단기 신호는 비용을 넘기 어렵다.

가설 하나는 다음으로 이루어진다.
- statement: 한 문장 주장. "어떤 특성이 클수록 이후 수익률이 높다/낮다" 꼴로, 특성을 분명히 쓴다.
- mechanism: 왜 그런지 한 문장 (투자자 행동, 위험 보상, 정보 확산, 제약 등)
- category: 아래 카테고리 중 하나. 맞는 게 없으면 other와 other_label(짧은 하위 라벨)
- info_types: 특성을 재는 데 필요한 정보 유형 (아래 목록에서, 개념 수준. 필드 이름은 정하지 않는다)
- direction: "+" = 특성이 클수록 이후 수익률이 높다, "-" = 클수록 낮다
- horizon: 특성을 재는 시간 척도 short | mid | long

카테고리
{categories}

정보 유형
{info_types}

시간 척도: {horizons}"""

SYSTEM_TRANS = """너는 경제적 가설을 연산자 문법의 템플릿으로 번역한다. 출력은 지정한 JSON 형식만 쓴다.

{spec}

{rules}
번역 규칙 (가설 방식)
- 템플릿은 가설이 말하는 특성의 크기를 잰다. 값이 클수록 그 특성이 강해야 한다.
  기대 방향(+/−)은 우리가 신호에 곱하므로 템플릿에 neg로 넣지 않는다.
- 필드 슬롯의 허용 목록은 가설의 정보 유형에 속한 필드만 쓴다.
- 윈도우 슬롯이 있으면 그중 하나 이상은 가설의 시간 척도 값을 허용 목록에 포함해야 한다.
- 가설마다 구조가 서로 다른 템플릿을 낸다."""

SYSTEM_FID = """너는 가설과 수식 템플릿이 맞는지 채점한다. 템플릿은 가설이 말하는 특성의 크기를 재야 한다
(기대 방향은 따로 적용하므로 부호는 보지 않는다). 각 쌍에 1~5점을 준다.
5 = 가설의 특성을 정확히 잰다, 4 = 대체로 맞다, 3 = 부분적으로 맞다(핵심은 들어 있다),
2 = 관련은 있지만 다른 것을 잰다, 1 = 무관하다. 이유는 한 문장."""


def _hyp_schema(categories: list[str], info_types: list[str]) -> dict:
    item = {"type": "object", "additionalProperties": False,
            "required": ["statement", "mechanism", "category", "other_label", "info_types", "direction", "horizon"],
            "properties": {"statement": {"type": "string"}, "mechanism": {"type": "string"},
                           "category": {"type": "string", "enum": categories},
                           "other_label": {"type": "string"},
                           "info_types": {"type": "array", "items": {"type": "string", "enum": info_types}},
                           "direction": {"type": "string", "enum": ["+", "-"]},
                           "horizon": {"type": "string", "enum": ["short", "mid", "long"]}}}
    return {"type": "object", "additionalProperties": False, "required": ["hypotheses"],
            "properties": {"hypotheses": {"type": "array", "items": item}}}


TRANS_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["translations"],
    "properties": {"translations": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["hypothesis_id", "templates"],
        "properties": {"hypothesis_id": {"type": "integer"}, "templates": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["expr", "slots"],
            "properties": {"expr": {"type": "string"}, "slots": {"type": "array", "items": SLOT_SCHEMA}}}}}}}},
}
FID_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["scores"],
    "properties": {"scores": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["index", "score", "reason"],
        "properties": {"index": {"type": "integer"}, "score": {"type": "integer"}, "reason": {"type": "string"}}}}},
}


@dataclass
class Hypothesis:
    id: int
    statement: str
    mechanism: str
    category: str
    other_label: str
    info_types: list[str]
    direction: str
    horizon: str
    round: int

    @property
    def sign(self) -> int:
        return 1 if self.direction == "+" else -1

    def brief(self) -> str:
        return (f"[{self.category}{'/' + self.other_label if self.category == 'other' and self.other_label else ''}"
                f", {self.direction}, {self.horizon}, {'·'.join(self.info_types)}] {self.statement}")


@dataclass
class Pair:
    hypothesis: Hypothesis
    template: Template
    fidelity: int
    fidelity_reason: str


@dataclass
class GenStatsC:
    hyp_requested: int = 0
    hyp_returned: int = 0
    hyp_valid: int = 0
    tmpl_returned: int = 0
    tmpl_valid_first: int = 0
    tmpl_valid_after_repair: int = 0
    tmpl_invalid: int = 0
    duplicates: int = 0
    fidelity_dropped: int = 0
    fidelity_scores: list[int] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


class LLMHypothesisGeneratorC:
    def __init__(self, grammar: Grammar, llm: LLM, *, templates_per_hypothesis: int = 2, repair_rounds: int = 2,
                 min_combinations: int = 1, min_fidelity: int = 3):
        self.g, self.llm = grammar, llm
        self.m, self.repair_rounds = templates_per_hypothesis, repair_rounds
        self.min_combinations, self.min_fidelity = min_combinations, min_fidelity
        cats = load_yaml("categories.yaml")
        self.categories: dict[str, dict] = cats["categories"]
        self.categories_version = cats["version"]
        self.info_types = sorted(grammar.info_types)
        self.sys_hyp = SYSTEM_HYP.format(
            categories="\n".join(f"- {k}: {v['desc']}" for k, v in self.categories.items()),
            info_types="\n".join(f"- {t}: {INFO_DESC.get(t, '')}" for t in self.info_types),
            horizons=", ".join(f"{k}={v}" for k, v in HORIZON_DESC.items()))
        self.sys_trans = SYSTEM_TRANS.format(spec=grammar_spec(grammar),
                                             rules=TEMPLATE_RULES.format(min_comb=min_combinations, orientation=ORIENT_HYP))
        self.hyp_schema = _hyp_schema(list(self.categories), self.info_types)
        self.stats = GenStatsC()
        self.next_id = 0
        self.score_desc: str | None = None        # v2: 피드백의 점수 설명을 바꾼다 (적합도)

    # ------------------------------------------------------------ 1. 가설
    def _feedback(self, history: list[dict], n_best: int = 8, n_recent: int = 6) -> str:
        if not history:
            return "아직 평가한 가설이 없다."
        by_h: dict[int, dict] = {}
        for h in history:
            e = by_h.setdefault(h["hypothesis_id"], {"brief": h["hypothesis_brief"], "scores": []})
            e["scores"].append(h["score"])
        items = list(by_h.items())
        best_of = lambda e: max([s for s in e["scores"] if s == s], default=float("-inf"))
        best = sorted(items, key=lambda kv: -best_of(kv[1]))[:n_best]
        recent = [kv for kv in items[-n_recent:] if kv not in best]
        fmt = lambda kv: (f"- {kv[1]['brief']}\n    템플릿 점수: "
                          + ", ".join("없음" if s != s else f"{s:+.2f}" for s in kv[1]["scores"]))
        out = [f"지금까지 가설 {len(by_h)}개를 평가했다. " + (self.score_desc or "점수가 높을수록 좋다 (학습·검증 구간 비용 차감 IR을 합치고 "
               "두 구간 차이를 감점한 값, 템플릿을 여러 번 채운 중앙값. 방향은 가설의 direction을 적용한 값)."),
               "점수가 높은 가설:", *map(fmt, best)]
        if recent:
            out += ["최근 가설:", *map(fmt, recent)]
        return "\n".join(out)

    def propose(self, n: int, history: list[dict], round_: int, categories: list[str] | None,
                seed: int | None, directive: str = "") -> list[Hypothesis]:
        """directive: H2 이후 제안 단계 목표 (카테고리·정보 유형 조합). 비어 있으면 이전과 같은 프롬프트."""
        self.stats.hyp_requested += n
        if categories:
            ask = (f"새 가설 {len(categories)}개를 세워라. 카테고리는 차례로 {', '.join(categories)} 이다. "
                   "서로 다른 신호 원천·메커니즘을 써라.")
        else:
            ask = (f"새 가설 {n}개를 세워라. 위 가설과 겹치지 않게, 서로도 다르게. "
                   "점수가 높은 가설을 다듬거나 새로운 메커니즘을 시도해도 된다.")
        msgs = [{"role": "system", "content": self.sys_hyp},
                {"role": "user", "content": f"{self._feedback(history)}\n\n{ask}{directive}"}]
        try:
            items = json.loads(self.llm.chat(msgs, json_schema=self.hyp_schema, schema_name="hypotheses",
                                             seed=seed, tag="hypotheses"))["hypotheses"]
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            self.stats.errors.append(f"가설 JSON 파싱 실패: {e}")
            return []
        out = []
        for it in items[: len(categories) if categories else n]:
            self.stats.hyp_returned += 1
            types = [t for t in dict.fromkeys(it.get("info_types", [])) if t in self.g.info_types]
            if (it.get("category") not in self.categories or not types or it.get("direction") not in ("+", "-")
                    or it.get("horizon") not in self.g.scales or not it.get("statement")):
                self.stats.errors.append(f"가설 형식 오류: {json.dumps(it, ensure_ascii=False)[:200]}")
                continue
            out.append(Hypothesis(self.next_id, it["statement"].strip(), it.get("mechanism", "").strip(),
                                  it["category"], it.get("other_label", "").strip(), types, it["direction"],
                                  it["horizon"], round_))
            self.next_id += 1
            self.stats.hyp_valid += 1
        return out

    # ------------------------------------------------------------ 2. 번역
    def _check_rules(self, h: Hypothesis, t: Template) -> None:
        bad = {}
        for name, s in t.slots.items():
            if s.kind == "field":
                outside = [f for f in s.allowed if self.g.fields[f]["info_type"] not in h.info_types]
                if outside:
                    bad[f"${name}"] = outside
        if bad:
            raise ExprError(f"필드 슬롯에 가설의 정보 유형({', '.join(h.info_types)}) 밖의 필드가 있다: {bad}")
        wins = [s for s in t.slots.values() if s.kind == "window"]
        fixed = [n.window for n in t.expr.walk() if n.window is not None]
        horizon = set(self.g.scales[h.horizon])
        if (wins or fixed) and not (any(horizon & set(s.allowed) for s in wins) or horizon & set(fixed)):
            raise ExprError(f"윈도우 중 하나 이상은 가설의 시간 척도 {h.horizon}={sorted(horizon)} 값을 허용해야 한다 "
                            "(재무 필드만 쓰는 시계열 연산은 60 이상이라 short가 안 된다. 그럴 땐 가설에 맞게 구조를 바꿔라)")

    def translate(self, hyps: list[Hypothesis], seen: set[str], seed: int | None,
                  extra_check=None) -> list[tuple[Hypothesis, Template]]:
        """extra_check(h, t): H2 이후 추가 검사. 실패하면 ExprError (수정 요청에 들어간다)."""
        by_id = {h.id: h for h in hyps}
        listing = "\n".join(f"- hypothesis_id {h.id}: {h.brief()}\n  메커니즘: {h.mechanism}" for h in hyps)
        msgs = [{"role": "system", "content": self.sys_trans},
                {"role": "user", "content": f"아래 가설마다 템플릿 {self.m}개를 만들어라.\n{listing}"}]
        pending = self._ask_trans(msgs, seed, "translate")
        out: list[tuple[Hypothesis, Template]] = []
        for round_ in range(self.repair_rounds + 1):
            errors = []
            for hid, item in pending:
                h = by_id.get(hid)
                if h is None:
                    continue
                self.stats.tmpl_returned += round_ == 0
                try:
                    t = self.g.template(item["expr"], slots_from_llm(item["slots"]))
                    check_fill_space(t, self.min_combinations)
                    self._check_rules(h, t)
                    if extra_check is not None:
                        extra_check(h, t)
                except (ExprError, KeyError, TypeError, ValueError) as e:
                    errors.append((hid, item, str(e)))
                    continue
                key = f"{h.direction}|{t.text}|{json.dumps({k: s.allowed for k, s in sorted(t.slots.items())})}"
                if key in seen:
                    self.stats.duplicates += 1
                    continue
                seen.add(key)
                out.append((h, t))
                if round_ == 0:
                    self.stats.tmpl_valid_first += 1
                else:
                    self.stats.tmpl_valid_after_repair += 1
            if not errors or round_ == self.repair_rounds:
                self.stats.tmpl_invalid += len(errors)
                self.stats.errors += [e for _, _, e in errors]
                break
            fix = "\n".join(f"{i + 1}. hypothesis_id {hid}: {it.get('expr')} | 슬롯 "
                            f"{json.dumps(it.get('slots'), ensure_ascii=False)}\n   오류: {err}"
                            for i, (hid, it, err) in enumerate(errors))
            sent = {"translations": [{"hypothesis_id": hid, "templates": [it]} for hid, it in pending]}
            msgs = msgs + [{"role": "assistant", "content": json.dumps(sent, ensure_ascii=False)},
                           {"role": "user", "content": f"아래 템플릿이 검사에 실패했다. 고친 템플릿만 다시 내라 "
                                                       f"(hypothesis_id는 그대로).\n{fix}"}]
            pending = self._ask_trans(msgs, seed, f"repair{round_ + 1}")
        return out

    def _ask_trans(self, msgs, seed, tag) -> list[tuple[int, dict]]:
        text = self.llm.chat(msgs, json_schema=TRANS_SCHEMA, schema_name="translations", seed=seed, tag=tag)
        try:
            data = json.loads(text)["translations"]
            return [(int(tr["hypothesis_id"]), it) for tr in data for it in tr["templates"][: self.m]
                    if isinstance(it, dict) and "expr" in it and "slots" in it]
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            self.stats.errors.append(f"번역 JSON 파싱 실패: {text[:200]}")
            return []

    # ------------------------------------------------------------ 3. 정합성
    def fidelity(self, pairs: list[tuple[Hypothesis, Template]], seed: int | None) -> list[Pair]:
        if not pairs:
            return []
        listing = "\n".join(f"{i}. 가설: {h.statement} (특성을 재는 정보: {', '.join(h.info_types)}, "
                            f"시간 척도 {h.horizon})\n   템플릿: {t.text} | {slots_to_text({k: s.spec for k, s in t.slots.items()})}"
                            for i, (h, t) in enumerate(pairs))
        msgs = [{"role": "system", "content": SYSTEM_FID},
                {"role": "user", "content": f"아래 {len(pairs)}쌍을 채점하라 (index는 번호 그대로).\n{listing}"}]
        scores: dict[int, tuple[int, str]] = {}
        try:
            text = self.llm.chat(msgs, json_schema=FID_SCHEMA, schema_name="fidelity", temperature=0.0,
                                 seed=seed, tag="fidelity")
            for s in json.loads(text)["scores"]:
                scores[int(s["index"])] = (int(s["score"]), s.get("reason", ""))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
            self.stats.errors.append(f"정합성 JSON 파싱 실패: {e}")
        out = []
        for i, (h, t) in enumerate(pairs):
            sc, why = scores.get(i, (0, "채점 없음"))
            self.stats.fidelity_scores.append(sc)
            if sc < self.min_fidelity:
                self.stats.fidelity_dropped += 1
                continue
            out.append(Pair(h, t, sc, why))
        return out

    def round(self, n_hyp: int, history: list[dict], seen: set[str], round_: int,
              categories: list[str] | None, seed: int | None) -> tuple[list[Hypothesis], list[Pair]]:
        hyps = self.propose(n_hyp, history, round_, categories, seed)
        pairs = self.translate(hyps, seen, seed) if hyps else []
        return hyps, self.fidelity(pairs, seed)


def hypothesis_record(h: Hypothesis) -> dict:
    return asdict(h)
