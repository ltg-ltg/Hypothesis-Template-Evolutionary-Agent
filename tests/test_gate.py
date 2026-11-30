"""2단계 수율 게이트: t 분위수 근사, Welch 하한, 판정 규칙."""
import numpy as np
import pytest

from hte.run.gate import t_quantile, verdict, welch_lower

BASE = np.array([1, 3, 1, 3, 3, 2, 0, 3, 1, 1, 2, 2, 2, 2, 1, 2, 1, 3, 0, 2])   # V2B_d 시드 10~29


def test_t_quantile_close_to_tables():
    assert t_quantile(0.95, 10) == pytest.approx(1.8125, abs=2e-3)
    assert t_quantile(0.95, 38) == pytest.approx(1.6860, abs=1e-3)
    assert t_quantile(0.95, 1e9) == pytest.approx(1.6449, abs=1e-3)


def test_same_distribution_passes_and_qwen_like_fails():
    same = welch_lower(BASE, BASE)
    assert same["diff"] == 0 and -0.7 < same["lower"] < -0.4         # 반폭 약 0.5
    assert verdict(same, 20) == "통과"
    qwen = np.array([0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1])   # 평균 0.6
    res = welch_lower(qwen, BASE)
    assert res["lower"] < -0.7 and verdict(res, 20) == "탈락"


def test_too_few_runs():
    assert verdict(welch_lower(BASE[:10], BASE), 10).startswith("판정 불가")
