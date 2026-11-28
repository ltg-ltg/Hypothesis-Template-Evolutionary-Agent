import numpy as np

import hte.eval.template_eval as te
from hte.expr.grammar import Grammar

G = Grammar()
T = G.template("ts_mean($F1, $W1)", {"F1": {"fields": ["close", "open", "high", "low"]}, "W1": {"values": [5, 10, 20]}})


class _Ev:
    def evaluate(self, node):
        return np.zeros((3, 3), dtype=np.float32)


class _Data:
    cfg = {"nw_lags": 4}

    def metrics(self, sig, seg, return_series=False):
        return {}


def _run(monkeypatch, value, staged, max_fills=None):
    monkeypatch.setattr(te, "score", lambda mt, mv, cfg: value)
    return te.evaluate_template(T, G, _Ev(), _Data(), {"k": 5}, np.random.default_rng(0), staged=staged,
                                max_fills=max_fills)


def test_staged_k_promotion(monkeypatch):
    lo = _run(monkeypatch, 0.0, (3, 8, 0.04))
    hi = _run(monkeypatch, 0.5, (3, 8, 0.04))
    base = _run(monkeypatch, 0.5, None)
    assert (lo["n_fills"], lo["promoted"]) == (3, False)
    assert (hi["n_fills"], hi["promoted"]) == (8, True)
    assert base["n_fills"] == 5 and "promoted" not in base
    assert _run(monkeypatch, 0.5, (3, 8, 0.04), max_fills=6)["n_fills"] == 6
    assert _run(monkeypatch, 0.5, (3, 8, 0.04), max_fills=2)["n_fills"] == 2
