import numpy as np
import pytest

from hte.config import load_yaml
from hte.expr.grammar import Grammar
from hte.expr.nodes import ExprError
from hte.gen.hypothesis import Hypothesis
from hte.gen.proposal import ProposalTargeter, template_info_types

G = Grammar()
CATS = load_yaml("categories.yaml")["categories"] if "categories" in load_yaml("categories.yaml") else load_yaml("categories.yaml")


def _h(cat, types):
    return Hypothesis(0, "s", "m", cat, "", types, "+", "mid", 1)


def test_target_prefers_least_category_and_unused_pair():
    tg = ProposalTargeter(G, CATS, np.random.default_rng(0))
    active = [{"hypothesis": _h(c, ["return"])} for c in CATS if c not in ("other", "quality")]
    cat, pair = tg.target(active)
    assert cat == "quality" and "balance" in pair
    tg.observe(_h("quality", list(pair)))
    assert frozenset(pair) in tg.used
    assert tg.target(active, "volume")[0] == "volume"
    assert tg.hyp_ok(_h("quality", [*pair, "size"]), "quality", pair)
    assert not tg.hyp_ok(_h("quality", [pair[0]]), "quality", pair)


def test_template_check_requires_both_types():
    tg = ProposalTargeter(G, CATS, np.random.default_rng(0))
    t = G.template("div($F1, $F2)", {"F1": {"info_types": ["earnings"]}, "F2": {"info_types": ["size"]}})
    assert template_info_types(G, t) == {"earnings", "size"}
    tg.template_check(("earnings", "size"))(None, t)
    with pytest.raises(ExprError):
        tg.template_check(("earnings", "volume"))(None, t)
