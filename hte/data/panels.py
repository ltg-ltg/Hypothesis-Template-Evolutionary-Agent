"""패널 로더. hte.data.build가 만든 배열을 메모리 매핑으로 읽는다.

    p = Panels.load()
    close = p["close"]            # float32 (T × N), 읽기 전용
    p.universe, p.has_trade       # bool (T × N)
    p.dates, p.tickers            # DatetimeIndex, Index
    p.rows("2016-01-01", "2021-12-31")   # 날짜 구간의 행 slice
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import data_config


class Panels:
    def __init__(self, panel_dir: Path):
        self.dir = Path(panel_dir)
        self.meta = json.loads((self.dir / "meta.json").read_text(encoding="utf-8"))
        self.dates = pd.DatetimeIndex(np.load(self.dir / "dates.npy"))
        self.tickers = pd.Index(self.meta["tickers"])
        self.fields: dict[str, dict] = self.meta["fields"]
        self._cache: dict[str, np.ndarray] = {}

    @classmethod
    def load(cls, panel_dir: Path | None = None) -> "Panels":
        return cls(panel_dir or Path(data_config()["panel_dir"]))

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.dates), len(self.tickers)

    def __getitem__(self, name: str) -> np.ndarray:
        if name not in self._cache:
            if name not in self.meta["arrays"]:
                raise KeyError(f"패널에 없는 배열: {name}")
            self._cache[name] = np.load(self.dir / f"{name}.npy", mmap_mode="r")
        return self._cache[name]

    @property
    def universe(self) -> np.ndarray:
        return self["universe"]

    @property
    def has_trade(self) -> np.ndarray:
        return self["has_trade"]

    def rows(self, start, end) -> slice:
        """[start, end] 날짜 구간에 해당하는 행."""
        lo = self.dates.searchsorted(pd.Timestamp(start), side="left")
        hi = self.dates.searchsorted(pd.Timestamp(end), side="right")
        return slice(int(lo), int(hi))

    def frame(self, name: str, start=None, end=None) -> pd.DataFrame:
        """디버깅용 DataFrame 보기."""
        r = self.rows(start or self.dates[0], end or self.dates[-1])
        return pd.DataFrame(np.asarray(self[name][r]), index=self.dates[r], columns=self.tickers)
