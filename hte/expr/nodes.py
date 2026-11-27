"""수식·템플릿 AST와 파서.

문법 (텍스트)
    expr   := op "(" args ")" | field | $slot | number
    필드 자리의 $이름  = 필드 슬롯     예: ts_mean($F1, $W1)
    윈도우 자리의 $이름 = 윈도우 슬롯   (ts·ts2 연산자의 마지막 인자)
    숫자는 binary 연산자의 인자로만 쓸 수 있다 (상수).

슬롯이 하나도 없으면 완성 수식이고, 있으면 템플릿이다. 둘은 같은 Node로 표현한다.
파서 오류 메시지는 LLM에게 그대로 되돌려 재생성에 쓰므로, 위치와 고칠 방법을 적는다.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from functools import cached_property
from typing import Iterator


class ExprError(ValueError):
    """수식이 문법·단위·제약에 맞지 않는다."""


@dataclass(frozen=True)
class Node:
    op: str                          # 연산자 이름, 또는 리프: "field" | "fslot" | "const"
    children: tuple["Node", ...] = ()
    name: str | None = None          # field: 필드 이름, fslot: 슬롯 이름
    value: float | None = None       # const
    window: int | None = None        # ts·ts2: 고정 윈도우
    wslot: str | None = None         # ts·ts2: 윈도우 슬롯 이름

    @property
    def is_leaf(self) -> bool:
        return self.op in ("field", "fslot", "const")

    @cached_property
    def depth(self) -> int:
        return 0 if self.is_leaf else 1 + max(c.depth for c in self.children)

    @cached_property
    def n_nodes(self) -> int:
        return 1 + sum(c.n_nodes for c in self.children)

    @cached_property
    def text(self) -> str:
        if self.op == "field":
            return self.name
        if self.op == "fslot":
            return f"${self.name}"
        if self.op == "const":
            return format_const(self.value)
        args = [c.text for c in self.children]
        if self.window is not None:
            args.append(str(self.window))
        elif self.wslot is not None:
            args.append(f"${self.wslot}")
        return f"{self.op}({', '.join(args)})"

    def __str__(self) -> str:
        return self.text

    def walk(self) -> Iterator["Node"]:
        yield self
        for c in self.children:
            yield from c.walk()

    @cached_property
    def field_slots(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(n.name for n in self.walk() if n.op == "fslot"))

    @cached_property
    def window_slots(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(n.wslot for n in self.walk() if n.wslot is not None))

    @property
    def is_template(self) -> bool:
        return bool(self.field_slots or self.window_slots)


def format_const(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else repr(float(v))


TOKEN = re.compile(r"\s*(?:(?P<num>-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)|(?P<slot>\$[A-Za-z_]\w*)"
                   r"|(?P<name>[A-Za-z_]\w*)|(?P<punct>[(),]))")


def tokenize(text: str) -> list[tuple[str, str, int]]:
    out, pos = [], 0
    text = text.rstrip()
    while pos < len(text):
        m = TOKEN.match(text, pos)
        if not m:
            raise ExprError(f"{pos}번째 글자 '{text[pos]}'를 읽을 수 없다. "
                            "연산자(인자, ...), 필드 이름, $슬롯, 숫자만 쓸 수 있다")
        kind = m.lastgroup
        out.append((kind, m.group(kind), m.start(kind)))
        pos = m.end()
    return out


def parse(text: str, ops: dict[str, str], known_fields: set[str]) -> Node:
    """ops: {연산자 이름: kind}."""
    tokens = tokenize(text)
    if not tokens:
        raise ExprError("빈 수식")
    node, pos = _parse(tokens, 0, ops, known_fields)
    if pos != len(tokens):
        raise ExprError(f"수식이 끝난 뒤에 '{tokens[pos][1]}'가 더 있다 (괄호 짝을 확인)")
    return node


ARITY = {"unary": 1, "binary": 2, "ts": 1, "ts2": 2, "cs": 1}


def _suggest(name: str, choices: list[str]) -> str:
    close = difflib.get_close_matches(name, choices, n=3, cutoff=0.6)
    return f" 비슷한 이름: {', '.join(close)}" if close else ""


def _parse(tokens, pos, ops, known_fields) -> tuple[Node, int]:
    if pos >= len(tokens):
        raise ExprError("수식이 중간에 끝났다 (인자나 닫는 괄호가 빠졌다)")
    kind, tok, at = tokens[pos]
    if kind == "num":
        return Node("const", value=float(tok)), pos + 1
    if kind == "slot":
        return Node("fslot", name=tok[1:]), pos + 1
    if kind != "name":
        raise ExprError(f"{at}번째 글자: '{tok}' 자리에 인자가 와야 한다")
    is_call = pos + 1 < len(tokens) and tokens[pos + 1][1] == "("
    if not is_call:
        if tok not in known_fields:
            hint = " 연산자라면 괄호와 인자가 필요하다." if tok in ops else ""
            raise ExprError(f"모르는 필드 '{tok}'.{hint}{_suggest(tok, sorted(known_fields))}")
        return Node("field", name=tok), pos + 1
    k = ops.get(tok)
    if k is None:
        raise ExprError(f"모르는 연산자 '{tok}'.{_suggest(tok, sorted(ops))}")
    pos += 2
    args: list = []
    while True:
        if pos < len(tokens) and tokens[pos][1] == ")" and not args:
            break
        if k in ("ts", "ts2") and len(args) == ARITY[k]:
            # 윈도우 자리: 정수 또는 $슬롯
            if pos >= len(tokens):
                raise ExprError(f"{tok}: 윈도우 인자가 빠졌다")
            wk, wt, wat = tokens[pos]
            if wk == "slot":
                args.append(("wslot", wt[1:]))
            elif wk == "num" and float(wt).is_integer() and int(float(wt)) >= 1:
                args.append(("window", int(float(wt))))
            else:
                raise ExprError(f"{tok}: 마지막 인자(윈도우)는 1 이상의 정수 또는 $슬롯이어야 한다. 받은 값 '{wt}'")
            pos += 1
        else:
            child, pos = _parse(tokens, pos, ops, known_fields)
            args.append(child)
        if pos >= len(tokens):
            raise ExprError(f"{tok}(: 닫는 괄호가 없다")
        sep = tokens[pos][1]
        pos += 1
        if sep == ")":
            break
        if sep != ",":
            raise ExprError(f"{tok}(: 인자 사이에 ',' 또는 ')'가 와야 하는데 '{sep}'가 왔다")
    n_expr = ARITY[k]
    need = n_expr + (1 if k in ("ts", "ts2") else 0)
    if len(args) != need:
        form = {"unary": "f(x)", "binary": "f(x, y)", "ts": "f(x, 윈도우)", "ts2": "f(x, y, 윈도우)",
                "cs": "f(x)"}[k]
        raise ExprError(f"{tok}는 인자 {need}개 {form}인데 {len(args)}개를 받았다")
    children = tuple(args[:n_expr])
    window = wslot = None
    if k in ("ts", "ts2"):
        wkind, wval = args[-1]
        window, wslot = (wval, None) if wkind == "window" else (None, wval)
    for c in children:
        if not isinstance(c, Node):
            raise ExprError(f"{tok}: 수식 자리에 윈도우가 왔다")
        if c.op == "const" and k != "binary":
            raise ExprError(f"{tok}: 상수({c.text})는 add·sub·mul·div 같은 binary 연산자의 인자로만 쓸 수 있다")
    if k == "binary" and all(c.op == "const" for c in children):
        raise ExprError(f"{tok}: 두 인자가 모두 상수다")
    return Node(tok, children, window=window, wslot=wslot), pos
