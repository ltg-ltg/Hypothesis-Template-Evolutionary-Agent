"""연산자 구현. 입력·출력은 (날짜 × 종목) float64 배열, 행은 거래일 오름차순.

- 시계열 연산자는 그날까지의 값만 쓴다 (tests/test_expr.py에서 자른 데이터와 비교해 확인).
- 시계열 윈도우는 값이 min_periods_ratio 이상 있어야 결과를 낸다 (NaN은 건너뛴다).
- 횡단면 연산자는 호출하는 쪽(Evaluator)이 유니버스 밖을 NaN으로 지운 입력을 받는다.
- ±inf는 NaN으로 바꾼다.
"""
from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor

import bottleneck as bn
import numpy as np

_THREADS = min(16, os.cpu_count() or 1)
REL_EPS = 1e-10          # 분산이 값 크기의 이 비율보다 작으면 0으로 본다 (누적합 반올림 잡음 제거)


class Ops:
    def __init__(self, min_periods_ratio: float = 0.8, min_cs_count: int = 10):
        self.ratio = min_periods_ratio
        self.min_cs = min_cs_count

    def mp(self, w: int) -> int:
        return w if w <= 2 else max(2, math.ceil(w * self.ratio))

    # ---------------------------------------------------------------- 원소별
    @staticmethod
    def neg(x):
        return -x

    @staticmethod
    def abs(x):
        return np.abs(x)

    @staticmethod
    def sign(x):
        return np.sign(x)

    @staticmethod
    def log(x):
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(x > 0, np.log(np.where(x > 0, x, 1.0)), np.nan)

    @staticmethod
    def slog(x):
        return np.sign(x) * np.log1p(np.abs(x))

    @staticmethod
    def add(x, y):
        return x + y

    @staticmethod
    def sub(x, y):
        return x - y

    @staticmethod
    def mul(x, y):
        return _clean(x * y)

    @staticmethod
    def div(x, y):
        with np.errstate(invalid="ignore", divide="ignore"):
            return _clean(x / np.where(y != 0, y, np.nan))

    # ---------------------------------------------------------------- 시계열
    def ts_mean(self, x, w):
        return bn.move_mean(x, w, min_count=self.mp(w), axis=0)

    def ts_sum(self, x, w):
        return bn.move_sum(x, w, min_count=self.mp(w), axis=0)

    def ts_std(self, x, w):
        sd = bn.move_std(x, w, min_count=self.mp(w), axis=0)
        mean = bn.move_mean(x, w, min_count=self.mp(w), axis=0)
        with np.errstate(invalid="ignore"):
            return np.where(sd * sd <= REL_EPS * mean * mean, 0.0, sd)

    def ts_zscore(self, x, w):
        mean = bn.move_mean(x, w, min_count=self.mp(w), axis=0)
        sd = self.ts_std(x, w)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(sd > 0, (x - mean) / np.where(sd > 0, sd, 1.0), np.nan)

    def ts_rank(self, x, w):
        """윈도우 안에서 오늘 값의 순위를 0~1로 (가장 작으면 0, 가장 크면 1, 동률은 평균).

        move_rank가 느려서(창 길이에 비례) 종목 열을 나눠 스레드로 돌린다.
        """
        k = self.mp(w)
        n = x.shape[1]
        if x.size < 2_000_000 or n < 64:
            r = bn.move_rank(x, w, min_count=k, axis=0)
        else:
            step = max(32, n // (2 * _THREADS))
            parts = [slice(i, i + step) for i in range(0, n, step)]
            with ThreadPoolExecutor(_THREADS) as ex:
                r = np.hstack(list(ex.map(lambda s: bn.move_rank(x[:, s], w, min_count=k, axis=0), parts)))
        return (r + 1.0) / 2.0

    def ts_min(self, x, w):
        return bn.move_min(x, w, min_count=self.mp(w), axis=0)

    def ts_max(self, x, w):
        return bn.move_max(x, w, min_count=self.mp(w), axis=0)

    @staticmethod
    def ts_delay(x, w):
        out = np.full_like(x, np.nan)
        if w < len(x):
            out[w:] = x[:-w]
        return out

    def ts_delta(self, x, w):
        return x - self.ts_delay(x, w)

    def ts_pct(self, x, w):
        d = self.ts_delay(x, w)
        with np.errstate(invalid="ignore", divide="ignore"):
            return _clean((x - d) / np.where(d != 0, np.abs(d), np.nan))

    def ts_decay(self, x, w):
        """선형 가중 평균. 가중치는 오늘 w, 어제 w−1, ..., w−1일 전 1. NaN은 빼고 가중치를 다시 맞춘다."""
        ok = np.isfinite(x)
        v = np.where(ok, x, 0.0)
        idx = np.arange(1, len(x) + 1, dtype=np.float64)[:, None]
        A, B = _csum(v), _csum(v * idx)            # Σx, Σi·x
        C, D = _csum(ok * 1.0), _csum(ok * idx)    # Σ1, Σi (유효한 칸만)
        shift = (idx - w)                           # 가중치 = i − (t − w)
        num = _wdiff(B, w) - shift * _wdiff(A, w)
        den = _wdiff(D, w) - shift * _wdiff(C, w)
        cnt = _wdiff(C, w)
        with np.errstate(invalid="ignore", divide="ignore"):
            out = num / den
        return np.where((cnt >= self.mp(w)) & ok, out, np.nan)

    def ts_corr(self, x, y, w):
        m = np.isfinite(x) & np.isfinite(y)
        xm, ym = np.where(m, x, np.nan), np.where(m, y, np.nan)
        k = self.mp(w)
        mx, my = bn.move_mean(xm, w, min_count=k, axis=0), bn.move_mean(ym, w, min_count=k, axis=0)
        mxy = bn.move_mean(xm * ym, w, min_count=k, axis=0)
        mxx, myy = bn.move_mean(xm * xm, w, min_count=k, axis=0), bn.move_mean(ym * ym, w, min_count=k, axis=0)
        vx, vy = mxx - mx * mx, myy - my * my
        with np.errstate(invalid="ignore", divide="ignore"):
            ok = (vx > REL_EPS * mxx) & (vy > REL_EPS * myy)
            corr = (mxy - mx * my) / np.sqrt(np.where(ok, vx * vy, np.nan))
        return np.clip(np.where(ok, corr, np.nan), -1.0, 1.0)

    # ---------------------------------------------------------------- 횡단면
    def rank(self, x):
        """날짜별 백분위 (동률은 평균 순위, 순위 / 유효 종목 수). 종목이 min_cs_count보다 적은 날은 NaN."""
        r = bn.nanrankdata(x, axis=1)
        n = np.isfinite(x).sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(n >= self.min_cs, r / n, np.nan)

    def zscore(self, x):
        n = np.isfinite(x).sum(axis=1, keepdims=True)
        mean = bn.nanmean(x, axis=1)[:, None]
        sd = bn.nanstd(x, axis=1)[:, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            out = (x - mean) / np.where(sd > 0, sd, np.nan)
        return np.where(n >= self.min_cs, out, np.nan)


def _clean(x):
    return np.where(np.isfinite(x), x, np.nan)


def _csum(v):
    return np.cumsum(v, axis=0)


def _wdiff(c, w):
    """누적합 c에서 길이 w 창의 합: c[t] − c[t−w]."""
    out = c.copy()
    out[w:] -= c[:-w]
    return out
