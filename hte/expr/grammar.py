"""문법: 파싱, 단위·제약 검사, 템플릿 슬롯, 슬롯 채우기, 정규형과 구조 키.

    g = Grammar()
    node = g.parse("ts_mean(div(close, vwap), 20)")          # 완성 수식
    g.check(node)

    t = g.template("ts_rank(div($F1, ts_mean($F1, $W1)), $W2)",
                   {"F1": {"info_types": ["volume"]}, "W1": {"scales": ["mid"]}, "W2": {"values": [5, 10]}})
    g.reference_fill(t)                 # 기준 슬롯 채우기 (대표 필드, 허용 목록의 중앙 윈도우)
    g.sample_fills(t, k=5, rng=rng)     # 기준 채우기 + 무작위 채우기, 서로 다름
    g.fill(t, assignment)               # → 완성 수식 Node
    g.structure_key(t.expr)             # 슬롯 값을 무시한 구조 (중복 판정용)

슬롯 규칙
- 필드 슬롯의 허용 목록은 info_types(정보 유형) 또는 fields(필드 이름)로 준다. 한 슬롯의 필드는 단위가 모두 같아야 한다.
- 윈도우 슬롯의 허용 목록은 scales(short·mid·long) 또는 values로 준다. 그 슬롯을 쓰는 연산자의 min_window와
  재무 필드 윈도우 하한에 맞지 않는 값은 뺀다. 남는 값이 없으면 오류.
- 같은 슬롯 이름이 여러 번 나오면 같은 값으로 채운다. 서로 다른 필드 슬롯은 가능하면 서로 다른 필드로 채운다.
"""
from __future__ import annotations

import hashlib
import itertools
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from ..config import CONFIG_DIR
from .nodes import ExprError, Node, parse

Unit = tuple[tuple[str, int], ...]
RATIO: Unit = ()


@dataclass(frozen=True)
class Slot:
    name: str
    kind: str                     # "field" | "window"
    allowed: tuple                # 필드 이름 또는 정수 윈도우
    spec: dict = field(default_factory=dict, compare=False, hash=False)   # 받은 원래 지정 (기록용)


@dataclass(frozen=True)
class Template:
    expr: Node
    slots: dict[str, Slot]

    @property
    def text(self) -> str:
        return self.expr.text

    def n_combinations(self) -> int:
        return int(np.prod([len(s.allowed) for s in self.slots.values()])) if self.slots else 1


class Grammar:
    def __init__(self, grammar_path: Path | None = None, fields_path: Path | None = None):
        g = yaml.safe_load((grammar_path or CONFIG_DIR / "grammar.yaml").read_text(encoding="utf-8"))
        f = yaml.safe_load((fields_path or CONFIG_DIR / "fields.yaml").read_text(encoding="utf-8"))
        self.version = g["grammar_version"]
        self.operators: dict[str, dict] = g["operators"]
        self.ops = {name: spec["kind"] for name, spec in self.operators.items()}
        self.scales: dict[str, list[int]] = g["windows"]
        self.constraints: dict = g["constraints"]
        self.numeric: dict = g["numeric"]
        self.sampling: dict = g.get("sampling", {})
        self.fields: dict[str, dict] = f["fields"]
        self.field_catalog_version = f["version"]
        self.representatives: dict[str, str] = f.get("representatives", {})
        self._units = {name: tuple(sorted((k, v) for k, v in dims.items() if v)) for name, dims in f["units"].items()}
        self.info_types: dict[str, list[str]] = {}
        for name, spec in self.fields.items():
            self.info_types.setdefault(spec["info_type"], []).append(name)

    # ------------------------------------------------------------ 기본
    def kind(self, op: str) -> str:
        return self.ops[op]

    def parse(self, text: str) -> Node:
        return parse(text, self.ops, set(self.fields))

    def field_unit(self, name: str) -> Unit:
        return self._units[self.fields[name]["unit"]]

    def is_fundamental(self, name: str) -> bool:
        return self.fields[name]["source"] == "fundamental"

    # ------------------------------------------------------------ 단위
    def unit(self, node: Node, slot_units: dict[str, Unit] | None = None) -> Unit:
        if node.op == "field":
            return self.field_unit(node.name)
        if node.op == "fslot":
            if not slot_units or node.name not in slot_units:
                raise ExprError(f"슬롯 ${node.name}의 허용 목록이 정의되지 않았다")
            return slot_units[node.name]
        if node.op == "const":
            return RATIO
        spec = self.operators[node.op]
        units = [self.unit(c, slot_units) for c in node.children]
        rule = spec["unit"]
        if rule == "ratio":
            out = RATIO
        elif rule == "same":
            out = units[0]
        elif rule == "equal":
            if units[0] != units[1]:
                raise ExprError(f"{node.op}: 두 인자의 단위가 다르다 ({_fmt(units[0])} vs {_fmt(units[1])}). "
                                f"div로 비율을 만들거나 rank·zscore로 무차원화한 뒤 더하라: {node.text}")
            out = units[0]
        elif rule in ("mul", "div"):
            sgn = 1 if rule == "mul" else -1
            dims = dict(units[0])
            for k, v in units[1]:
                dims[k] = dims.get(k, 0) + sgn * v
            out = tuple(sorted((k, v) for k, v in dims.items() if v))
        else:
            raise ValueError(f"모르는 단위 규칙: {rule}")
        cap = self.constraints["max_unit_power"]
        if any(abs(v) > cap for _, v in out):
            raise ExprError(f"{node.op}: 단위 지수가 {cap}를 넘는다 ({_fmt(out)}): {node.text}")
        return out

    # ------------------------------------------------------------ 검사
    def _fundamental_only(self, node: Node, slot_fields: dict[str, tuple] | None) -> bool:
        """하위 수식의 필드가 모두 재무 필드인가 (상수는 무시)."""
        names = []
        for n in node.walk():
            if n.op == "field":
                names.append(n.name)
            elif n.op == "fslot":
                names.extend((slot_fields or {}).get(n.name, ()))
        return bool(names) and all(self.is_fundamental(x) for x in names)

    def min_window(self, node: Node, slot_fields: dict[str, tuple] | None = None) -> int:
        """ts·ts2 노드에 허용되는 최소 윈도우."""
        lo = int(self.operators[node.op].get("min_window", 1))
        if any(self._fundamental_only(c, slot_fields) for c in node.children):
            lo = max(lo, int(self.constraints["min_window_fundamental"]))
        return lo

    def _check_shape(self, node: Node) -> None:
        c = self.constraints
        if node.is_leaf:
            raise ExprError("필드 하나나 상수만으로는 수식이 아니다. 연산자를 하나 이상 써라")
        if node.depth > c["max_depth"]:
            raise ExprError(f"깊이 {node.depth}가 상한 {c['max_depth']}를 넘는다: {node.text}")
        if node.n_nodes > c["max_nodes"]:
            raise ExprError(f"노드 {node.n_nodes}개가 상한 {c['max_nodes']}를 넘는다: {node.text}")
        n_const = sum(n.op == "const" for n in node.walk())
        if n_const > c["max_consts"]:
            raise ExprError(f"상수 {n_const}개가 상한 {c['max_consts']}를 넘는다")

    def check(self, node: Node) -> Unit:
        """완성 수식 검사. 결과 단위를 돌려준다."""
        if node.is_template:
            raise ExprError(f"슬롯이 남아 있다: {node.text}")
        self._check_shape(node)
        for n in node.walk():
            if n.window is not None:
                lo = self.min_window(n)
                if n.window < lo:
                    raise ExprError(f"{n.op}의 윈도우 {n.window}가 하한 {lo}보다 작다: {n.text}")
        return self.unit(node)

    # ------------------------------------------------------------ 템플릿
    def _field_slot(self, name: str, spec: dict) -> Slot:
        if "fields" in spec:
            allowed = list(dict.fromkeys(spec["fields"]))
            bad = [x for x in allowed if x not in self.fields]
            if bad:
                raise ExprError(f"슬롯 ${name}: 모르는 필드 {bad}")
        elif "info_types" in spec:
            bad = [t for t in spec["info_types"] if t not in self.info_types]
            if bad:
                raise ExprError(f"슬롯 ${name}: 모르는 정보 유형 {bad}. 가능한 값: {sorted(self.info_types)}")
            allowed = [x for t in spec["info_types"] for x in self.info_types[t]]
        else:
            raise ExprError(f"슬롯 ${name}: fields 또는 info_types가 필요하다")
        if not allowed:
            raise ExprError(f"슬롯 ${name}: 허용 필드가 비었다")
        return Slot(name, "field", tuple(allowed), dict(spec))

    def _window_values(self, name: str, spec: dict) -> list[int]:
        if "values" in spec:
            vals = spec["values"]
        elif "scales" in spec:
            bad = [s for s in spec["scales"] if s not in self.scales]
            if bad:
                raise ExprError(f"슬롯 ${name}: 모르는 시간 척도 {bad}. 가능한 값: {sorted(self.scales)}")
            vals = [w for s in spec["scales"] for w in self.scales[s]]
        else:
            raise ExprError(f"슬롯 ${name}: scales 또는 values가 필요하다")
        if not all(isinstance(v, (int, np.integer)) and v >= 1 for v in vals):
            raise ExprError(f"슬롯 ${name}: 윈도우는 1 이상의 정수여야 한다: {vals}")
        return sorted(set(int(v) for v in vals))

    def template(self, text: str | Node, slots: dict[str, dict]) -> Template:
        expr = self.parse(text) if isinstance(text, str) else text
        fnames, wnames = set(expr.field_slots), set(expr.window_slots)
        both = fnames & wnames
        if both:
            raise ExprError(f"같은 슬롯 이름을 필드와 윈도우에 함께 썼다: {sorted(both)}")
        missing = (fnames | wnames) - set(slots)
        if missing:
            raise ExprError(f"허용 목록이 없는 슬롯: {sorted('$' + m for m in missing)}")
        unused = set(slots) - fnames - wnames
        if unused:
            raise ExprError(f"수식에 쓰이지 않은 슬롯 정의: {sorted('$' + u for u in unused)}")
        self._check_shape(expr)

        out: dict[str, Slot] = {}
        for name in expr.field_slots:
            out[name] = self._field_slot(name, slots[name])
        slot_fields = {n: s.allowed for n, s in out.items()}
        # 한 슬롯에 단위가 다른 필드가 섞여도 된다. 단, 슬롯 단위의 모든 조합에서 단위 검사를 통과해야 한다
        # (예: div($F1, ts_mean($F1, $W1))는 volume·trading_value 어느 쪽이든 무차원이라 통과).
        options = {n: sorted({self.field_unit(x) for x in s.allowed}) for n, s in out.items()}
        names = list(options)
        for combo in itertools.product(*(options[n] for n in names)):
            try:
                self.unit(expr, dict(zip(names, combo)))
            except ExprError as e:
                if all(len(options[n]) == 1 for n in names):
                    raise
                mixed = {n: {_fmt(u): [x for x in out[n].allowed if self.field_unit(x) == u] for u in options[n]}
                         for n in names if len(options[n]) > 1}
                raise ExprError(f"슬롯에 단위가 다른 필드가 섞여 일부 채우기가 단위 검사에 걸린다 {mixed}. "
                                f"단위별로 슬롯을 나누거나 비율·rank로 무차원화하라. ({e})") from None

        # 윈도우 슬롯: 쓰이는 모든 자리의 하한을 만족하는 값만 남긴다
        lows: dict[str, int] = {}
        for n in expr.walk():
            if n.window is not None:
                lo = self.min_window(n, slot_fields)
                if n.window < lo:
                    raise ExprError(f"{n.op}의 윈도우 {n.window}가 하한 {lo}보다 작다: {n.text}")
            if n.wslot is not None:
                lows[n.wslot] = max(lows.get(n.wslot, 1), self.min_window(n, slot_fields))
        for name in expr.window_slots:
            vals = self._window_values(name, slots[name])
            kept = [v for v in vals if v >= lows[name]]
            if not kept:
                raise ExprError(f"슬롯 ${name}: 허용 윈도우 {vals}가 모두 하한 {lows[name]}보다 작다 "
                                f"(연산자 최소 윈도우 또는 재무 필드 하한). 더 긴 시간 척도를 써라")
            out[name] = Slot(name, "window", tuple(kept), dict(slots[name]))
        return Template(expr, out)

    def fill(self, t: Template, assignment: dict) -> Node:
        """슬롯을 값으로 채운 완성 수식."""
        for name, slot in t.slots.items():
            if name not in assignment:
                raise ExprError(f"슬롯 ${name}의 값이 없다")
            if assignment[name] not in slot.allowed:
                raise ExprError(f"슬롯 ${name}의 값 {assignment[name]!r}가 허용 목록 밖이다")

        def sub(n: Node) -> Node:
            if n.op == "fslot":
                return Node("field", name=assignment[n.name])
            if n.is_leaf:
                return n
            kids = tuple(sub(c) for c in n.children)
            if n.wslot is not None:
                return Node(n.op, kids, window=int(assignment[n.wslot]))
            return Node(n.op, kids, window=n.window)

        node = sub(t.expr)
        self.check(node)
        return node

    def valid_fill(self, t: Template, assignment: dict) -> bool:
        try:
            self.fill(t, assignment)
            return True
        except ExprError:
            return False

    def reference_fill(self, t: Template) -> dict:
        """기준 슬롯: 필드는 정보 유형의 대표 필드, 윈도우는 허용 목록의 중앙 원소.

        필드 슬롯끼리는 가능하면 서로 다른 필드를 쓴다.
        """
        out, used = {}, set()
        for name, slot in t.slots.items():
            if slot.kind == "window":
                out[name] = slot.allowed[(len(slot.allowed) - 1) // 2]
                continue
            prefs = [self.representatives.get(self.fields[x]["info_type"]) for x in slot.allowed]
            order = [p for p in dict.fromkeys(prefs) if p in slot.allowed] + list(slot.allowed)
            pick = next((x for x in order if x not in used), order[0])
            out[name] = pick
            used.add(pick)
        return out

    def sample_fills(self, t: Template, k: int, rng: np.random.Generator, include_reference: bool = True,
                     max_tries: int = 200) -> list[dict]:
        """서로 다른 채우기 최대 k개. 첫 번째는 기준 채우기 (include_reference, 검사를 통과할 때).

        검사(단위·윈도우 하한)를 통과하지 못하는 조합은 건너뛴다. 한 슬롯에 가격·재무 필드가 섞이면
        재무 필드 + 짧은 윈도우 같은 조합이 무효가 될 수 있다. 검사는 고르는 시점에 해서, 무효 조합을 만나지
        않는 템플릿은 난수 소비와 결과가 이전과 같다.
        """
        fills: list[dict] = []
        seen = set()

        def add(a: dict) -> None:
            key = tuple(sorted(a.items()))
            if key in seen:
                return
            seen.add(key)
            if self.valid_fill(t, a):
                fills.append(a)

        if include_reference:
            add(self.reference_fill(t))
        names = list(t.slots)
        total = t.n_combinations()
        if total <= max(k * 3, 64):
            # 조합이 적으면 전체에서 비복원 추출
            combos = list(itertools.product(*(t.slots[n].allowed for n in names)))
            rng.shuffle(combos)
            ranked = sorted(combos, key=lambda c: _dup_fields(t, dict(zip(names, c))))   # 필드가 겹치지 않는 것 먼저
            for c in ranked:
                if len(fills) >= k:
                    break
                add(dict(zip(names, (_py(v) for v in c))))
            return fills[:k]
        for _ in range(max_tries):
            if len(fills) >= k:
                break
            a = {n: _py(t.slots[n].allowed[rng.integers(len(t.slots[n].allowed))]) for n in names}
            if _dup_fields(t, a) and rng.random() < 0.9:
                continue
            add(a)
        return fills[:k]

    # ------------------------------------------------------------ 정규형
    def canonical(self, node: Node) -> Node:
        """교환 법칙이 있는 연산자의 인자를 정렬한 형태."""
        if node.is_leaf:
            return node
        kids = tuple(self.canonical(c) for c in node.children)
        if self.operators[node.op].get("commutative"):
            kids = tuple(sorted(kids, key=lambda c: c.text))
        return Node(node.op, kids, window=node.window, wslot=node.wslot)

    def alpha_id(self, node: Node) -> str:
        return hashlib.sha1(self.canonical(node).text.encode()).hexdigest()[:12]

    def structure_key(self, node: Node) -> str:
        """슬롯 값·필드·윈도우·상수를 지운 구조. 같은 템플릿의 다른 채우기는 같은 키를 갖는다."""
        def strip(n: Node) -> str:
            if n.op in ("field", "fslot"):
                return "F"
            if n.op == "const":
                return "C"
            args = [strip(c) for c in n.children]
            if self.operators[n.op].get("commutative"):
                args.sort()
            if n.window is not None or n.wslot is not None:
                args.append("W")
            return f"{n.op}({','.join(args)})"
        return strip(node)


def _py(v):
    return int(v) if isinstance(v, (np.integer,)) else v


def _dup_fields(t: Template, a: dict) -> bool:
    vals = [a[n] for n, s in t.slots.items() if s.kind == "field"]
    return len(vals) != len(set(vals))


def _fmt(u: Unit) -> str:
    return "무차원" if not u else "·".join(f"{k}^{v}" for k, v in u)
