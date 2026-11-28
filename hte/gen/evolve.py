"""방식 D: C + 진단 피드백 + 반성 메모리 + 변이·교차.

변이: 부모의 진단을 보고 원인 단계 하나만 고친다.
    hypothesis  가설(주장·방향·정보 유형·시간 척도)을 고치고, 템플릿은 새 가설에 맞게 다시 번역
    structure   가설은 그대로, 템플릿 구조를 바꾼다
    slots       가설·구조는 그대로, 슬롯 허용 목록만 바꾼다
    한 단계만 바뀌었는지는 코드가 검사한다. 어기면 오류를 되돌려 고치게 한다.
교차: 가설이 다른 부모 둘의 고성과 부분을 결합한 가설 하나 + 템플릿 하나. 정보 유형은 두 부모의 합집합 안에서.
번역 규칙·슬롯 조합 하한·정합성 채점은 C와 같다.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from ..expr.grammar import Template
from ..expr.nodes import ExprError
from ..eval.template_eval import check_fill_space
from .diagnostics import diagnosis_text
from .hypothesis import SYSTEM_HYP, SYSTEM_TRANS, Hypothesis, LLMHypothesisGeneratorC, _hyp_schema
from .prompts import ORIENT_HYP, SLOT_SCHEMA, TEMPLATE_RULES, grammar_spec, slots_from_llm

EVO_RULES = """진화 규칙
- 변이(mutation)는 원인 단계 하나만 고친다. target으로 무엇을 고쳤는지 밝힌다.
  hypothesis: 가설(주장·메커니즘·방향·정보 유형·시간 척도 중 하나 이상)을 고치고, 템플릿은 새 가설에 맞게 다시 번역한다.
  structure: 가설은 그대로 두고(필드를 그대로 복사), 템플릿 구조를 바꾼다.
  slots: 가설과 템플릿 수식은 그대로 두고, 슬롯 허용 목록만 바꾼다.
- 교차(crossover)는 두 부모 가설의 메커니즘과 템플릿의 좋은 부분(항)을 결합한 새 가설과 템플릿을 만든다.
  target은 crossover. 정보 유형은 두 부모의 정보 유형 안에서 고른다.
- 진단의 실패 유형과 반성 메모리를 보고, 같은 실패를 반복하지 않게 고친다."""


def _evo_schema(categories, info_types) -> dict:
    hyp_item = _hyp_schema(categories, info_types)["properties"]["hypotheses"]["items"]
    return {"type": "object", "additionalProperties": False,
            "required": ["target", "rationale", "hypothesis", "template"],
            "properties": {"target": {"type": "string", "enum": ["hypothesis", "structure", "slots", "crossover"]},
                           "rationale": {"type": "string"}, "hypothesis": hyp_item,
                           "template": {"type": "object", "additionalProperties": False, "required": ["expr", "slots"],
                                        "properties": {"expr": {"type": "string"},
                                                       "slots": {"type": "array", "items": SLOT_SCHEMA}}}}}


def _hkey(h: Hypothesis) -> tuple:
    return (h.direction, tuple(sorted(h.info_types)), h.horizon, h.category)


@dataclass
class Child:
    op: str                    # mutate:hypothesis | mutate:structure | mutate:slots | crossover
    parents: list[int]
    hypothesis: Hypothesis
    template: Template
    rationale: str


class LLMEvolverD:
    def __init__(self, cgen: LLMHypothesisGeneratorC, repair_rounds: int = 1):
        self.c, self.g, self.llm = cgen, cgen.g, cgen.llm
        self.repair_rounds = repair_rounds
        hyp_part = SYSTEM_HYP.format(
            categories="\n".join(f"- {k}: {v['desc']}" for k, v in cgen.categories.items()),
            info_types="\n".join(f"- {t}" for t in cgen.info_types),
            horizons="short, mid, long")
        trans_part = SYSTEM_TRANS.format(spec=grammar_spec(self.g),
                                         rules=TEMPLATE_RULES.format(min_comb=cgen.min_combinations,
                                                                     orientation=ORIENT_HYP))
        self.system = f"{hyp_part}\n\n{trans_part}\n\n{EVO_RULES}\n출력은 지정한 JSON 형식만 쓴다."
        self.schema = _evo_schema(list(cgen.categories), cgen.info_types)
        self.stats = {"requested": 0, "valid_first": 0, "valid_after_repair": 0, "invalid": 0, "duplicates": 0,
                      "by_op": {}, "errors": []}

    # ------------------------------------------------------------ 요청
    def _parse(self, item: dict, round_: int) -> tuple[Hypothesis, Template]:
        hd = item["hypothesis"]
        types = [t for t in dict.fromkeys(hd.get("info_types", [])) if t in self.g.info_types]
        if hd.get("category") not in self.c.categories or not types or hd.get("direction") not in ("+", "-") \
                or hd.get("horizon") not in self.g.scales:
            raise ExprError(f"가설 형식 오류: 카테고리·정보 유형·방향·시간 척도를 확인하라 ({json.dumps(hd, ensure_ascii=False)[:150]})")
        h = Hypothesis(-1, hd["statement"].strip(), hd.get("mechanism", "").strip(), hd["category"],
                       hd.get("other_label", "").strip(), types, hd["direction"], hd["horizon"], round_)
        t = self.g.template(item["template"]["expr"], slots_from_llm(item["template"]["slots"]))
        check_fill_space(t, self.c.min_combinations)
        self.c._check_rules(h, t)
        return h, t

    def _check_one_stage(self, target: str, parent: dict, h: Hypothesis, t: Template) -> None:
        ph, pt = parent["hypothesis"], parent["template"]
        same_h = _hkey(h) == _hkey(ph)
        if target == "slots":
            if not same_h or t.text != pt.text:
                raise ExprError("target=slots인데 가설(방향·정보 유형·시간 척도·카테고리)이나 템플릿 수식이 바뀌었다. "
                                f"수식은 {pt.text} 그대로 두고 슬롯 허용 목록만 바꿔라")
            if {k: s.allowed for k, s in t.slots.items()} == {k: s.allowed for k, s in pt.slots.items()}:
                raise ExprError("target=slots인데 슬롯 허용 목록이 부모와 같다")
        elif target == "structure":
            if not same_h:
                raise ExprError("target=structure인데 가설의 방향·정보 유형·시간 척도·카테고리가 바뀌었다. 가설은 그대로 복사하라")
            if t.text == pt.text:
                raise ExprError("target=structure인데 템플릿 수식이 부모와 같다")
        elif target == "hypothesis":
            if same_h and h.statement == ph.statement:
                raise ExprError("target=hypothesis인데 가설이 부모와 같다")

    def _request(self, user: str, kind: str, parents: list[dict], round_: int, seen: set[str],
                 seed: int | None, forbidden_check=None, targets=None, rule_check=None) -> Child | None:
        """forbidden_check: E 이후. 템플릿 수식을 받아 금지 패턴이면 ExprError를 낸다.
        targets, rule_check: G2 재계획. 허용 target과 자식 검사 함수(parent, h, t)."""
        self.stats["requested"] += 1
        msgs = [{"role": "system", "content": self.system}, {"role": "user", "content": user}]
        for attempt in range(self.repair_rounds + 1):
            text = self.llm.chat(msgs, json_schema=self.schema, schema_name="evolve", seed=seed, tag=f"{kind}{attempt}")
            try:
                item = json.loads(text)
                target = item["target"]
                if kind == "crossover" and target != "crossover":
                    raise ExprError("교차 요청이다. target은 crossover여야 한다")
                if kind == "mutate" and target == "crossover":
                    raise ExprError("변이 요청이다. target은 hypothesis·structure·slots 중 하나")
                if targets is not None and target not in targets:
                    raise ExprError(f"재계획 규칙: target은 {' 또는 '.join(targets)}여야 한다 (지금 {target})")
                h, t = self._parse(item, round_)
                if forbidden_check is not None:
                    forbidden_check(t.expr)
                if kind == "mutate":
                    self._check_one_stage(target, parents[0], h, t)
                    if rule_check is not None:
                        rule_check(parents[0], h, t)
                else:
                    allowed = set(parents[0]["hypothesis"].info_types) | set(parents[1]["hypothesis"].info_types)
                    extra = set(h.info_types) - allowed
                    if extra:
                        raise ExprError(f"교차 가설의 정보 유형은 두 부모의 정보 유형({sorted(allowed)}) 안에서 골라야 한다: {sorted(extra)}")
            except (ExprError, KeyError, TypeError, ValueError, json.JSONDecodeError) as e:
                if attempt == self.repair_rounds:
                    self.stats["invalid"] += 1
                    self.stats["errors"].append(f"{kind}: {e}"[:300])
                    return None
                msgs = msgs + [{"role": "assistant", "content": text},
                               {"role": "user", "content": f"검사에 실패했다. 고쳐서 다시 내라.\n오류: {e}"}]
                continue
            key = f"{h.direction}|{t.text}|{json.dumps({k: s.allowed for k, s in sorted(t.slots.items())})}"
            if key in seen:
                self.stats["duplicates"] += 1
                return None
            seen.add(key)
            self.stats["valid_first" if attempt == 0 else "valid_after_repair"] += 1
            op = f"mutate:{target}" if kind == "mutate" else "crossover"
            self.stats["by_op"][op] = self.stats["by_op"].get(op, 0) + 1
            h.id = self.c.next_id
            self.c.next_id += 1
            return Child(op, [p["id"] for p in parents], h, t, item.get("rationale", ""))
        return None

    def mutate(self, parent: dict, memory_text: str, round_: int, seen: set[str], seed: int | None,
               forbidden: list[str] | None = None, forbidden_check=None,
               targets=None, rule_check=None, rule_text: str = "") -> Child | None:
        user = (f"부모 개체의 진단:\n{diagnosis_text(parent)}\n\n{memory_text}\n\n"
                "이 부모를 변이하라. 진단에서 원인 단계 하나를 골라(target) 그것만 고친 가설과 템플릿 하나를 내라.")
        user += _forbidden_text(forbidden) + rule_text
        return self._request(user, "mutate", [parent], round_, seen, seed, forbidden_check, targets, rule_check)

    def crossover(self, p1: dict, p2: dict, memory_text: str, round_: int, seen: set[str],
                  seed: int | None, forbidden: list[str] | None = None, forbidden_check=None) -> Child | None:
        user = (f"부모 1의 진단:\n{diagnosis_text(p1)}\n\n부모 2의 진단:\n{diagnosis_text(p2)}\n\n{memory_text}\n\n"
                "두 부모를 교차하라. 두 가설의 메커니즘과 템플릿에서 성과가 좋은 부분을 결합한 새 가설과 템플릿 하나를 내라.")
        user += _forbidden_text(forbidden)
        return self._request(user, "crossover", [p1, p2], round_, seen, seed, forbidden_check)


def _forbidden_text(forbidden: list[str] | None) -> str:
    """E 이후. 없으면 빈 문자열이라 D의 프롬프트는 그대로다."""
    if not forbidden:
        return ""
    return ("\n\n금지 패턴 (풀에서 너무 자주 나온 부분 구조. F=필드, W=윈도우 자리. 이 구조를 템플릿에 넣지 마라): "
            + "; ".join(forbidden))
