"""LLM 프롬프트 조각. 문법 설명은 grammar.yaml·fields.yaml에서 만들어 설정과 어긋나지 않게 한다."""
from __future__ import annotations

from ..expr.grammar import Grammar

OP_DESC = {
    "neg": "−x", "abs": "|x|", "sign": "부호 (−1, 0, 1)", "log": "자연로그 (x>0만)",
    "slog": "sign(x)·log(1+|x|), 음수가 있는 값용",
    "add": "x + y (같은 단위)", "sub": "x − y (같은 단위)", "mul": "x · y", "div": "x / y (분모 0은 결측)",
    "ts_mean": "w일 평균", "ts_sum": "w일 합", "ts_std": "w일 표준편차", "ts_zscore": "(x − w일 평균) / w일 표준편차",
    "ts_rank": "w일 창에서 오늘 값의 순위 (0~1)", "ts_min": "w일 최소", "ts_max": "w일 최대",
    "ts_delta": "x − w일 전 x", "ts_delay": "w일 전 x", "ts_pct": "(x − w일 전 x) / |w일 전 x|",
    "ts_decay": "w일 선형 가중 평균 (최근일 가중 큼, 평활화·저회전)", "ts_corr": "x와 y의 w일 상관",
    "rank": "날짜별 횡단면 백분위 (0~1)", "zscore": "날짜별 횡단면 표준화",
}
SIG = {"unary": "{op}(x)", "binary": "{op}(x, y)", "ts": "{op}(x, w)", "ts2": "{op}(x, y, w)", "cs": "{op}(x)"}
UNIT_KO = {"price": "원/주", "shares": "주", "krw": "원", "ratio": "무차원"}

TEMPLATE_RULES = """\
템플릿 작성 규칙
- 수식은 위 연산자만 쓴다. 필드 자리에는 $F1, $F2 … 같은 필드 슬롯을, 윈도우 자리(시계열 연산자의 마지막 인자)에는
  $W1, $W2 … 같은 윈도우 슬롯을 쓴다. 숫자 윈도우는 쓰지 않는다. 같은 슬롯 이름을 여러 번 쓰면 같은 값이 들어간다.
- 슬롯마다 허용 목록을 정한다.
  필드 슬롯: info_types(정보 유형 목록) 또는 fields(필드 이름 목록) 중 하나를 채우고 다른 하나는 빈 배열.
  윈도우 슬롯: scales(시간 척도 목록) 또는 values(정수 윈도우 목록) 중 하나를 채우고 다른 하나는 빈 배열.
  값은 우리가 허용 목록 안에서 여러 번 골라 평가하고 중앙값으로 점수를 낸다. 특정 값에만 맞는 구조는 점수가 낮다.
  슬롯 허용 값의 조합은 {min_comb}개 이상이어야 한다. 필드 슬롯에는 서로 바꿔 써도 뜻이 통하는 필드를 여러 개 준다.
- 단위: add·sub는 두 인자의 단위가 같아야 한다. 단위가 다른 값은 div로 비율을 만들거나 rank·zscore로 무차원화한 뒤 합친다.
  한 슬롯에 단위가 다른 필드를 섞으면, 모든 조합에서 단위가 맞아야 한다.
- 재무 필드(분기마다 바뀜)만 든 하위 수식의 시계열 윈도우는 60 이상이어야 한다.
- 상수(숫자)는 add·sub·mul·div의 인자로만, 2개까지.
{orientation}"""
# 방향 규칙: B는 템플릿 자체가 매수 신호, C 이후는 템플릿이 특성의 크기이고 방향은 코드가 적용한다
ORIENT_B = "- 신호는 클수록 매수하고 싶은 종목이다 (상위 20% 롱온리, 주간 리밸런싱, 거래비용 차감). 방향이 반대면 neg를 붙인다.\n"
ORIENT_HYP = ("- 템플릿 값은 가설의 특성이 강할수록 커야 한다. 매매는 상위 20% 롱온리, 주간 리밸런싱, 거래비용 차감이고, "
              "가설의 기대 방향은 우리가 적용한다.\n")


def grammar_spec(g: Grammar) -> str:
    c = g.constraints
    lines = ["연산자"]
    for kind in ("unary", "binary", "ts", "ts2", "cs"):
        for op, spec in g.operators.items():
            if spec["kind"] != kind:
                continue
            mw = f", 최소 윈도우 {spec['min_window']}" if spec.get("min_window", 1) > 1 else ""
            lines.append(f"- {SIG[kind].format(op=op)}: {OP_DESC.get(op, '')}{mw}")
    lines.append("\n정보 유형과 필드 (단위)")
    for t, names in sorted(g.info_types.items()):
        fs = ", ".join(f"{n}" for n in names)
        units = sorted({UNIT_KO.get(g.fields[n]["unit"], g.fields[n]["unit"]) for n in names})
        src = "재무" if all(g.is_fundamental(n) for n in names) else "가격"
        lines.append(f"- {t} [{src}, {'/'.join(units)}]: {fs}")
    lines.append("\n시간 척도별 윈도우 (거래일): " + ", ".join(f"{k}={v}" for k, v in g.scales.items()))
    lines.append(f"제약: 깊이 ≤ {c['max_depth']}, 노드 수 ≤ {c['max_nodes']}, 상수 ≤ {c['max_consts']}개")
    return "\n".join(lines)


SLOT_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["name", "kind", "info_types", "fields", "scales", "values"],
    "properties": {
        "name": {"type": "string"}, "kind": {"type": "string", "enum": ["field", "window"]},
        "info_types": {"type": "array", "items": {"type": "string"}},
        "fields": {"type": "array", "items": {"type": "string"}},
        "scales": {"type": "array", "items": {"type": "string"}},
        "values": {"type": "array", "items": {"type": "integer"}},
    },
}
TEMPLATES_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["templates"],
    "properties": {"templates": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["expr", "slots"],
        "properties": {"expr": {"type": "string"}, "slots": {"type": "array", "items": SLOT_SCHEMA}},
    }}},
}


def slots_from_llm(slots: list[dict]) -> dict[str, dict]:
    """LLM의 슬롯 목록 → Grammar.template의 슬롯 지정."""
    out = {}
    for s in slots:
        name = s["name"].lstrip("$")
        if s["kind"] == "field":
            out[name] = {"fields": s["fields"]} if s.get("fields") else {"info_types": s.get("info_types", [])}
        else:
            out[name] = {"values": s["values"]} if s.get("values") else {"scales": s.get("scales", [])}
    return out


def slots_to_text(slots: dict[str, dict]) -> str:
    parts = []
    for name, spec in slots.items():
        (k, v), = spec.items()
        parts.append(f"${name}∈{k}:{','.join(map(str, v))}")
    return "; ".join(parts)
