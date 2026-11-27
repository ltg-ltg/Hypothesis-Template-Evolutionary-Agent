"""정제 데이터 → (날짜 × 종목) numpy 패널.

    python -m hte.data.build

입력 ({data_root}/clean, {data_root}/fields)
    prices/{YYYY}.parquet       KRX 일별 매매 (원주가)
    share_info/{YYYY}.parquet   종목 기본 정보 (증권 구분, 주식 종류, 상장일, 소속부)
    adj_factors.parquet         수정계수. 앞에서부터 누적한 PIT 계수 (수정주가 = 원주가 × adj_factor)
    fundamental_events.parquet  재무 이벤트 (hte.data.fundamental 참고)

출력 ({panel_dir})
    {필드}.npy     float32 (T × N). config/fields.yaml의 모든 필드
    universe.npy   bool. 신호일 t의 매매 유니버스 (config/data.yaml)
    has_trade.npy  bool. 그날 거래가 있었는가 (정지일 False). 평가기가 진입일 체결 가능 여부로 쓴다
    adj_factor.npy float32
    dates.npy      datetime64[D] (T,)
    meta.json      종목 코드·이름·시장, 필드 목록, 입력 파일 요약, 빌드 설정

가격 처리
- 거래정지일은 시가·고가·저가·거래량이 0으로 오고 종가는 직전 값이 이어진다.
  → open/high/low/vwap은 NaN, volume·trading_value는 0, close는 그대로 (평가 가격).
- returns는 수정 종가의 전일 대비. 전일 행이 없으면 NaN.
- 상장폐지 종목도 마지막 거래일(정리매매 포함)까지 들어 있고, 그 뒤는 NaN이다.
"""
from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import data_config, field_catalog
from .fundamental import daily_fundamentals

log = logging.getLogger("hte.data.build")

PRICE_COLS = ["date", "ticker", "name", "market", "open", "high", "low", "close",
              "volume", "value", "mktcap", "shares"]
INFO_COLS = ["date", "ticker", "list_date", "market", "secugrp", "sect", "stock_type", "name"]


# ---------------------------------------------------------------- 읽기
def read_inputs(data_root: Path, start: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    clean = data_root / "clean"
    lo = pd.Timestamp(start)

    def years(table: str, cols: list[str]) -> pd.DataFrame:
        files = sorted(p for p in (clean / table).glob("*.parquet") if int(p.stem) >= lo.year)
        df = pd.concat([pd.read_parquet(p, columns=cols) for p in files], ignore_index=True)
        return df[df["date"] >= lo].reset_index(drop=True)

    prices = years("prices", PRICE_COLS)
    info = years("share_info", INFO_COLS)
    adj = pd.read_parquet(clean / "adj_factors.parquet")
    adj = adj[adj["date"] >= lo]
    events = pd.read_parquet(data_root / "fields" / "fundamental_events.parquet")
    return prices, info, adj, events


def input_summary(data_root: Path) -> dict:
    """입력 파일 요약 (재현 확인용): 파일 수, 총 바이트, 가장 늦은 수정 시각."""
    out = {}
    for rel in ("clean/prices", "clean/share_info", "clean/adj_factors.parquet",
                "fields/fundamental_events.parquet"):
        p = data_root / rel
        files = sorted(p.glob("*.parquet")) if p.is_dir() else [p]
        out[rel] = {"files": len(files), "bytes": sum(f.stat().st_size for f in files),
                    "mtime": time.strftime("%Y-%m-%dT%H:%M:%S",
                                           time.localtime(max(f.stat().st_mtime for f in files)))}
    return out


# ---------------------------------------------------------------- 변환
class Grid:
    """long 표 → wide 배열 변환기. dates × tickers 격자에 흩뿌린다."""

    def __init__(self, dates: pd.DatetimeIndex, tickers: pd.Index):
        self.dates, self.tickers = dates, tickers
        self.shape = (len(dates), len(tickers))

    def index(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        ti = self.dates.get_indexer(pd.to_datetime(df["date"]))
        tj = self.tickers.get_indexer(df["ticker"].astype(str))
        if (ti < 0).any() or (tj < 0).any():
            raise ValueError("격자 밖의 행이 있다")
        return ti, tj

    def scatter(self, ij, values, fill=np.nan, dtype=np.float64) -> np.ndarray:
        out = np.full(self.shape, fill, dtype=dtype)
        out[ij] = values
        return out


def _num(s: pd.Series) -> np.ndarray:
    return pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)


def price_fields(prices: pd.DataFrame, adj: pd.DataFrame, grid: Grid) -> tuple[dict, np.ndarray, np.ndarray]:
    """가격 필드, has_trade, adj_factor."""
    ij = grid.index(prices)
    o, h, l, c = (_num(prices[k]) for k in ("open", "high", "low", "close"))
    vol, val = _num(prices["volume"]), _num(prices["value"])
    traded = (vol > 0) & (o > 0)

    a = grid.scatter(grid.index(adj), adj["adj_factor"].to_numpy(dtype=np.float64))
    a = pd.DataFrame(a).ffill().to_numpy()
    listed = grid.scatter(ij, True, fill=False, dtype=bool)
    a = np.where(listed, np.nan_to_num(a, nan=1.0), np.nan)

    def wide(v, only_traded=False):
        if only_traded:
            v = np.where(traded, v, np.nan)
        return grid.scatter(ij, v)

    close_raw = wide(c)
    with np.errstate(invalid="ignore", divide="ignore"):
        vwap_raw = np.where(traded, val / vol, np.nan)
        close = close_raw * a
        prev = np.vstack([np.full((1, grid.shape[1]), np.nan), close[:-1]])
        returns = close / prev - 1
        fields = {
            "open": wide(o, True) * a, "high": wide(h, True) * a, "low": wide(l, True) * a,
            "close": close, "vwap": grid.scatter(ij, vwap_raw) * a, "returns": returns,
            "close_raw": close_raw,
            "volume": wide(np.where(traded, vol, 0.0)) / a,
            "trading_value": wide(np.where(traded, val, 0.0)),
            "market_cap": wide(_num(prices["mktcap"])),
            "shares": wide(_num(prices["shares"])) / a,
        }
    has_trade = grid.scatter(ij, traded, fill=False, dtype=bool)
    return fields, has_trade, a


def universe_mask(info: pd.DataFrame, fields: dict, has_trade: np.ndarray, grid: Grid,
                  cfg: dict) -> np.ndarray:
    """신호일 t의 매매 유니버스. t 종가까지의 정보만 쓴다."""
    ok = (info["market"].isin(cfg["markets"]) & info["secugrp"].isin(cfg["secugrp"])
          & info["stock_type"].isin(cfg["stock_type"]))
    for word in cfg["exclude_sect_contains"]:
        ok &= ~info["sect"].fillna("").str.contains(word, regex=False)
    for word in cfg["exclude_name_contains"]:
        ok &= ~info["name"].fillna("").str.contains(word, regex=False)
    age = (pd.to_datetime(info["date"]) - pd.to_datetime(info["list_date"])).dt.days
    ok &= age.fillna(-1).to_numpy() >= cfg["min_listed_days"]
    mask = grid.scatter(grid.index(info), ok.to_numpy(dtype=bool), fill=False, dtype=bool)

    with np.errstate(invalid="ignore"):
        mask &= fields["close_raw"] >= cfg["min_price"]
    w = cfg["adv_window"]
    adv = pd.DataFrame(fields["trading_value"]).rolling(w, min_periods=w).mean().to_numpy()
    with np.errstate(invalid="ignore"):
        mask &= adv >= cfg["min_adv"]
    if cfg.get("require_trade", True):
        mask &= has_trade
    n = cfg.get("exclude_days_before_delisting", 0)
    if n > 0:
        listed = np.isfinite(fields["close_raw"])
        T = listed.shape[0]
        last = T - 1 - np.argmax(listed[::-1], axis=0)          # 종목별 마지막 행
        gone = listed.any(axis=0) & (last < T - 1)
        rows = np.arange(T)[:, None]
        mask &= ~(gone[None, :] & (rows > last[None, :] - n) & (rows <= last[None, :]))
    return mask


# ---------------------------------------------------------------- 빌드
def build_arrays(prices: pd.DataFrame, info: pd.DataFrame, adj: pd.DataFrame, events: pd.DataFrame,
                 catalog: dict, ucfg: dict) -> tuple[pd.DatetimeIndex, pd.Index, dict, dict]:
    """메모리 안에서 패널을 만든다. 반환: dates, tickers, arrays({이름: 배열}), extra(메타)."""
    dates = pd.DatetimeIndex(sorted(pd.to_datetime(prices["date"]).unique()))
    tickers = pd.Index(sorted(prices["ticker"].astype(str).unique()))
    grid = Grid(dates, tickers)

    pf, has_trade, a = price_fields(prices, adj, grid)
    spec = catalog["fields"]
    arrays = {}
    for name, f in spec.items():
        if f["source"] == "price":
            if name not in pf:
                raise KeyError(f"가격 필드 계산식이 없다: {name}")
            arrays[name] = pf[name].astype(np.float32)
    fund = [n for n, f in spec.items() if f["source"] == "fundamental"]
    missing = [n for n in fund if n not in events.columns]
    if missing:
        raise KeyError(f"재무 이벤트에 없는 필드: {missing}")
    arrays.update(daily_fundamentals(events, dates, tickers, fund))

    arrays["universe"] = universe_mask(info, pf, has_trade, grid, ucfg)
    arrays["has_trade"] = has_trade
    arrays["adj_factor"] = a.astype(np.float32)

    last = prices.sort_values("date").drop_duplicates("ticker", keep="last").set_index("ticker")
    last.index = last.index.astype(str)
    extra = {"names": last["name"].reindex(tickers).astype(str).tolist(),
             "markets": last["market"].reindex(tickers).astype(str).tolist(),
             "last_date": [str(d.date()) for d in pd.to_datetime(last["date"].reindex(tickers))]}
    return dates, tickers, arrays, extra


def write_panels(out_dir: Path, dates, tickers, arrays: dict, extra: dict, meta: dict) -> None:
    tmp = out_dir.with_name(out_dir.name + "_tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    for name, arr in arrays.items():
        np.save(tmp / f"{name}.npy", arr)
    np.save(tmp / "dates.npy", dates.to_numpy().astype("datetime64[D]"))
    meta = {**meta, "shape": [len(dates), len(tickers)], "start": str(dates[0].date()),
            "end": str(dates[-1].date()), "tickers": tickers.tolist(), **extra,
            "arrays": sorted(arrays)}
    (tmp / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.rename(out_dir)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg, catalog = data_config(), field_catalog()
    root, out = Path(cfg["data_root"]), Path(cfg["panel_dir"])
    t0 = time.time()
    prices, info, adj, events = read_inputs(root, cfg["start"])
    log.info("읽기 %.0fs: prices %d행, share_info %d행, 재무 이벤트 %d행",
             time.time() - t0, len(prices), len(info), len(events))
    dates, tickers, arrays, extra = build_arrays(prices, info, adj, events, catalog, cfg["universe"])
    log.info("변환 %.0fs: %d일 × %d종목, 배열 %d개", time.time() - t0, len(dates), len(tickers), len(arrays))
    meta = {"built_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "data_root": str(root),
            "inputs": input_summary(root), "field_catalog_version": catalog["version"],
            "fields": catalog["fields"], "universe_config": cfg["universe"]}
    write_panels(out, dates, tickers, arrays, extra, meta)
    u = arrays["universe"]
    log.info("완료 %.0fs → %s. 유니버스 종목 수/일: 평균 %.0f, 최소 %d, 최대 %d",
             time.time() - t0, out, u.sum(1).mean(), u.sum(1).min(), u.sum(1).max())


if __name__ == "__main__":
    main()
