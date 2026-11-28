"""자유 형식 경로 (5단계 H3, DESIGN.md '자유 형식 경로').

LLM이 문법 안에서 숫자 윈도우까지 포함한 완성 수식을 직접 쓴다. 슬롯은 쓰지 않는다.
- 데이터에서 먼저 발견되는 후보, 템플릿 공간 밖의 후보가 들어올 길이다. 가설은 사후 설명(post_hoc)으로 붙인다.
- 부호 일치 검사를 적용하지 않는다 (방향은 수식 자체: 클수록 매수). 그래서 Hypothesis.direction은 항상 "+".
- 평가는 원래 수식 + 윈도우 섭동 변형의 중앙값 (hte/eval/template_eval.evaluate_expr). 통과 기준은 자유 형식 대조군.
코드 검사: 문법·단위·윈도우 하한, 슬롯 금지, 섭동 변형 수 하한, 금지 패턴, 중복(alpha_id). 어기면 오류를 되돌려 고치게 한다.
"""
from __future__ import annotations

import json

import numpy as np

from ..eval.template_eval import perturb_windows
from ..expr.grammar import Template
from ..expr.nodes import ExprError
from .hypothesis import INFO_DESC, Hypothesis, LLMHypothesisGeneratorC
from .prompts import grammar_spec

SYSTEM_FF = """너는 한국 주식(코스피·코스닥) 횡단면 알파 수식을 직접 쓴다. 출력은 지정한 JSON 형식만 쓴다.
매매 조건: 매주 신호 상위 20% 종목을 동일가중으로 사서 1주 보유 (롱온리), 왕복 거래비용 약 0.4%.
신호는 클수록 매수하고 싶은 종목이다. 방향이 반대면 neg를 붙인다.

{spec}

수식 작성 규칙
- 슬롯($F1, $W1 등)을 쓰지 않는다. 필드 이름과 숫자 윈도우를 직접 쓴 완성 수식 하나.
- 시계열 연산자를 하나 이상 쓴다. 윈도우는 시간 척도 목록 밖의 정수도 된다 (예: 15, 40, 90).
  우리는 윈도우를 ±1~2 바꾼 변형도 함께 평가해 중앙값으로 점수를 낸다. 특정 윈도우에만 맞는 수식은 점수가 낮다.
- 단위: add·sub는 두 인자의 단위가 같아야 한다. 단위가 다르면 div로 비율을 만들거나 rank·zscore로 무차원화한다.
- 재무 필드(분기마다 바뀜)만 든 하위 수식의 시계열 윈도우는 60 이상.
- 상수(숫자)는 add·sub·mul·div의 인자로만, 2개까지.
- rationale: 이 수식이 왜 수익률을 예측할 수 있는지 사후 설명 한두 문장.
- category: 아래 카테고리 중 가장 가까운 것. 맞는 게 없으면 other와 other_label.

카테고리
{categories}

정보 유형
{info_types}"""


def _schema(categories: list[str]) -> dict:
    return {"type": "object", "additionalProperties": False,
            "required": ["expr", "rationale", "category", "other_label"],
            "properties": {"expr": {"type": "string"}, "rationale": {"type": "string"},
                           "category": {"type": "string", "enum": categories}, "other_label": {"type": "string"}}}


def _horizon(g, node) -> str:
    w = max(n.window for n in node.walk() if n.window is not None)
    for name in ("short", "mid", "long"):
        if w <= max(g.scales[name]):
            return name
    return "long"


class FreeformGenerator:
    def __init__(self, cgen: LLMHypothesisGeneratorC, n_perturb: int, min_variants: int, repair_rounds: int = 1):
        self.c, self.g, self.llm = cgen, cgen.g, cgen.llm
        self.n_perturb, self.min_variants, self.repair_rounds = n_perturb, min_variants, repair_rounds
        self.system = SYSTEM_FF.format(
            spec=grammar_spec(self.g),
            categories="\n".join(f"- {k}: {v['desc']}" for k, v in cgen.categories.items()),
            info_types="\n".join(f"- {t}: {INFO_DESC.get(t, '')}" for t in cgen.info_types))
        self.schema = _schema(list(cgen.categories))
        self.seen: set[str] = set()                    # alpha_id
        self.stats = {"requested": 0, "valid_first": 0, "valid_after_repair": 0, "invalid": 0, "errors": []}

    def context(self, active: list[dict], n: int = 8) -> str:
        """활성 풀에서 점수가 높은 개체의 가장 좋은 완성 수식과 성과."""
        def best_expr(p):
            if not p["template"].slots:
                return p["template"].text
            fills = [f for f in (p.get("fills") or []) if f["score"] == f["score"]]
            if not fills:
                return p["template"].text
            f = max(fills, key=lambda f: f["score"])
            try:
                return self.g.fill(p["template"], f["fill"]).text
            except ExprError:
                return p["template"].text
        fit = lambda p: p["score"] if p["score"] == p["score"] else -np.inf
        top = sorted(active, key=lambda p: -fit(p))[:n]
        if not top:
            return "아직 평가한 신호가 없다."
        rows = [f"- {best_expr(p)} | 점수 {p['score']:+.2f}, 학습 IR {p.get('ir_net_train', np.nan):+.2f}, "
                f"검증 IR {p.get('ir_net_valid', np.nan):+.2f}, 회전율 {p.get('turnover_valid', np.nan):.2f}"
                + (" (방향: 가설 반대)" if getattr(p["hypothesis"], "direction", "+") == "-" else "")
                for p in top]
        return ("지금 풀에서 점수가 높은 신호 (점수 = 학습·검증 비용 차감 IR을 합치고 차이를 감점한 값; "
                "'가설 반대'는 수식 값이 작을수록 매수):\n" + "\n".join(rows))

    def generate(self, active: list[dict], memory_text: str, round_: int, seed: int | None,
                 forbidden: list[str] | None = None, forbidden_check=None) -> tuple[Hypothesis, Template] | None:
        self.stats["requested"] += 1
        user = (f"{self.context(active)}\n\n{memory_text}\n\n"
                "위 신호와 다른 완성 수식 하나를 써라. 위 신호의 필드만 바꾼 변형이 아니라, 다른 구조·정보 조합으로 "
                "기존 신호와 상관이 낮은 수식을 노려라.")
        if forbidden:
            user += ("\n\n금지 패턴 (풀에서 너무 자주 나온 부분 구조. F=필드, W=윈도우 자리. 이 구조를 쓰지 마라): "
                     + "; ".join(forbidden))
        msgs = [{"role": "system", "content": self.system}, {"role": "user", "content": user}]
        rng = np.random.default_rng(0)                  # 섭동 가능 여부 검사용 (평가 난수와 분리)
        for attempt in range(self.repair_rounds + 1):
            text = self.llm.chat(msgs, json_schema=self.schema, schema_name="freeform", seed=seed, tag=f"freeform{attempt}")
            try:
                item = json.loads(text)
                node = self.g.parse(item["expr"])
                if node.is_template:
                    raise ExprError("슬롯($)을 쓰지 마라. 필드 이름과 숫자 윈도우를 직접 써라")
                self.g.check(node)
                if len(perturb_windows(node, self.g, self.n_perturb, rng)) < self.min_variants:
                    raise ExprError("시계열 연산자의 윈도우를 하나 이상, 하한보다 넉넉하게 써라 (±1~2 바꾼 변형을 평가한다)")
                if forbidden_check is not None:
                    forbidden_check(node)
                key = self.g.alpha_id(node)
                if key in self.seen:
                    raise ExprError("이미 평가한 수식이다. 다른 수식을 써라")
                if item.get("category") not in self.c.categories:
                    raise ExprError("category가 목록에 없다")
            except (ExprError, KeyError, TypeError, ValueError, json.JSONDecodeError) as e:
                if attempt == self.repair_rounds:
                    self.stats["invalid"] += 1
                    self.stats["errors"].append(f"freeform: {e}"[:300])
                    return None
                msgs = msgs + [{"role": "assistant", "content": text},
                               {"role": "user", "content": f"검사에 실패했다. 고쳐서 다시 내라.\n오류: {e}"}]
                continue
            self.seen.add(key)
            self.stats["valid_first" if attempt == 0 else "valid_after_repair"] += 1
            fields = [n.name for n in node.walk() if n.op == "field"]
            types = list(dict.fromkeys(self.g.fields[f]["info_type"] for f in fields))
            h = Hypothesis(self.c.next_id, item.get("rationale", "").strip(), "(사후 설명, 자유 형식)",
                           item["category"], item.get("other_label", "").strip(), types, "+", _horizon(self.g, node),
                           round_)
            self.c.next_id += 1
            return h, Template(node, {})
        return None
