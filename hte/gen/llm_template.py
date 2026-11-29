"""방식 B: LLM이 가설 없이 문법만으로 템플릿을 만든다. 피드백은 점수뿐이다.

한 번 요청에 템플릿 여러 개를 받는다. 문법 검사에 실패한 템플릿은 오류 메시지를 되돌려 고치게 한다
(repair_rounds번까지). 통과한 템플릿만 평가로 넘긴다.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from ..eval.template_eval import check_fill_space
from ..expr.grammar import Grammar, Template
from ..expr.nodes import ExprError
from ..llm.client import LLM
from .prompts import ORIENT_B, TEMPLATE_RULES, TEMPLATES_SCHEMA, grammar_spec, slots_from_llm, slots_to_text

SYSTEM_B = """너는 한국 주식(코스피·코스닥) 횡단면 알파 수식을 설계한다.
주어진 연산자 문법으로 슬롯이 있는 템플릿을 만든다. 출력은 지정한 JSON 형식만 쓴다.

{spec}

{rules}"""


@dataclass
class GenStats:
    requested: int = 0
    returned: int = 0
    valid_first: int = 0          # 첫 응답에서 바로 통과
    valid_after_repair: int = 0
    invalid: int = 0
    duplicates: int = 0
    errors: list[str] = field(default_factory=list)


class LLMTemplateGeneratorB:
    def __init__(self, grammar: Grammar, llm: LLM, repair_rounds: int = 2, min_combinations: int = 1):
        self.g, self.llm, self.repair_rounds = grammar, llm, repair_rounds
        self.min_combinations = min_combinations
        self.system = SYSTEM_B.format(spec=grammar_spec(grammar),
                                    rules=TEMPLATE_RULES.format(min_comb=min_combinations, orientation=ORIENT_B))
        self.stats = GenStats()
        self.score_desc: str | None = None        # v2: 피드백의 점수 설명을 바꾼다 (적합도)

    def _feedback(self, history: list[dict], n_best: int = 12, n_recent: int = 8) -> str:
        """점수만 주는 피드백: 상위 n_best개와 최근 n_recent개."""
        if not history:
            return "아직 평가한 템플릿이 없다."
        scored = [h for h in history if h.get("score") == h.get("score")]   # NaN 제외
        best = sorted(scored, key=lambda h: -h["score"])[:n_best]
        recent = [h for h in history[-n_recent:] if h not in best]
        fmt = lambda h: f"- 점수 {h['score']:+.2f} | {h['template']} | {slots_to_text(h['slots'])}" \
            if h.get("score") == h.get("score") else f"- 점수 없음(신호가 거의 비었다) | {h['template']}"
        out = [f"지금까지 {len(history)}개 템플릿을 평가했다. " + (self.score_desc or "점수가 높을수록 좋다 "
               "(학습·검증 구간의 비용 차감 IR을 합치고 두 구간 차이를 감점한 값, K번 채운 중앙값)."),
               "상위 템플릿:", *map(fmt, best)]
        if recent:
            out += ["최근 템플릿:", *map(fmt, recent)]
        return "\n".join(out)

    def generate(self, n: int, history: list[dict], seen: set[str], seed: int | None = None,
                 user: str | None = None, extra_check=None, tag: str = "generate") -> list[Template]:
        """user: 요청 본문을 바꾼다 (v2-B 변이·교차). extra_check(t): 어기면 ExprError (금지 패턴 등)."""
        self.stats.requested += n
        if user is None:
            user = (f"{self._feedback(history)}\n\n"
                    f"새 템플릿 {n}개를 만들어라. 위 템플릿과 구조가 겹치지 않게, 서로도 다르게 만들어라.")
        msgs = [{"role": "system", "content": self.system}, {"role": "user", "content": user}]
        out: list[Template] = []
        pending = self._ask(msgs, seed, tag=tag)
        for round_ in range(self.repair_rounds + 1):
            errors = []
            for item in pending:
                self.stats.returned += round_ == 0
                try:
                    t = self.g.template(item["expr"], slots_from_llm(item["slots"]))
                    check_fill_space(t, self.min_combinations)
                    if extra_check is not None:
                        extra_check(t)
                except (ExprError, KeyError, TypeError, ValueError) as e:
                    errors.append((item, str(e)))
                    continue
                key = _template_key(t)
                if key in seen:
                    self.stats.duplicates += 1
                    continue
                seen.add(key)
                out.append(t)
                if round_ == 0:
                    self.stats.valid_first += 1
                else:
                    self.stats.valid_after_repair += 1
            if not errors or round_ == self.repair_rounds:
                self.stats.invalid += len(errors)
                self.stats.errors += [e for _, e in errors]
                break
            fix = "\n".join(f"{i + 1}. {it.get('expr')} | 슬롯 {json.dumps(it.get('slots'), ensure_ascii=False)}\n"
                            f"   오류: {err}" for i, (it, err) in enumerate(errors))
            msgs = msgs + [{"role": "assistant", "content": json.dumps({"templates": pending}, ensure_ascii=False)},
                           {"role": "user", "content": f"아래 템플릿이 문법 검사에 실패했다. 고친 템플릿만 다시 내라.\n{fix}"}]
            pending = self._ask(msgs, seed, tag=f"repair{round_ + 1}")
        return out

    def _ask(self, msgs, seed, tag) -> list[dict]:
        text = self.llm.chat(msgs, json_schema=TEMPLATES_SCHEMA, schema_name="templates", seed=seed, tag=tag)
        try:
            data = json.loads(text)
            items = data["templates"]
            return [it for it in items if isinstance(it, dict) and "expr" in it and "slots" in it]
        except (json.JSONDecodeError, KeyError, TypeError):
            self.stats.errors.append(f"JSON 파싱 실패: {text[:200]}")
            return []


def _template_key(t: Template) -> str:
    return t.text + "|" + json.dumps({k: s.allowed for k, s in sorted(t.slots.items())})
