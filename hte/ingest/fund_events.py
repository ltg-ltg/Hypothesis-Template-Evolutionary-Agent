"""[3] 재무 필드: 재무 패널 → 시점 기준 필드 값.

1) build_events: data/clean/fundamentals.parquet → data/fields/fundamental_events.parquet
   한 행 = 회사의 공시 접수일 하나. 그날까지 접수된 공시만으로 계산한 최신 회계기간의 필드 값이다.
   정정본이 들어오면 그 접수일에 새 행이 생긴다.

2) (날짜 × 종목) 변환은 hte.data.fundamental.daily_fundamentals가 한다 (패널 빌드 단계).

필드 (계정은 config/accounts.yaml):
    시점 값:  {계정}            기말 잔액
              {계정}_yoy        전년 같은 분기 말 대비 증가율
    기간 값:  {계정}_ttm        최근 4개 분기 합
              {계정}_q          최근 분기 값
              {계정}_q_yoy      전년 같은 분기 대비 증가율

- TTM = 직전 사업연도 연간 + 당기 누적 − 전년 같은 기간 누적 (사업보고서 시점에는 연간 값 그대로).
  누적 값만 쓰므로 분기 값 재작성의 영향을 받지 않는다. 세 값 모두 각 기간의 보고서(와 정정본)에서 온다.
- 연결(CFS)이 있으면 연결, 없으면 별도(OFS). 최신 기간의 구분을 과거 기간 조회에도 그대로 쓰고
  fs_div 열에 남긴다. 구분이 바뀌는 해에는 전년 값이 없어 증가율과 TTM이 빈다.
- 증가율은 (당기 − 전기) / |전기|. 전기가 0이면 빈다.

실행: python -m hte.ingest.fund_events
"""
from __future__ import annotations

import logging
from datetime import timedelta

import numpy as np
import pandas as pd
import yaml

from .paths import ACCOUNTS_YAML, CLEAN, FIELDS
log = logging.getLogger("fields_fundamental")
PANEL = CLEAN / "fundamentals.parquet"
EVENTS = FIELDS / "fundamental_events.parquet"
NAN = float("nan")
KEYS = ["corp_code", "stock_code", "rcept_dt", "period_end", "fq", "fs_div"]


def account_kinds() -> dict[str, str]:
    spec = yaml.safe_load(ACCOUNTS_YAML.read_text(encoding="utf-8"))["accounts"]
    return {name: acc["kind"] for name, acc in spec.items()}


def field_names(kinds: dict[str, str]) -> list[str]:
    out = []
    for name, kind in kinds.items():
        out += [name, f"{name}_yoy"] if kind == "stock" else [f"{name}_ttm", f"{name}_q", f"{name}_q_yoy"]
    return out


def growth(cur: float, prev: float) -> float:
    if cur != cur or prev != prev or prev == 0:
        return NAN
    return (cur - prev) / abs(prev)


def corp_events(rows: list[tuple], kinds: dict[str, str]) -> list[dict]:
    """한 회사의 패널 행(접수 순서로 정렬됨) → 접수일별 필드 값."""
    # state[fs_div][(account, (연, 월))] = (value, value_q, months, fiscal_start)
    state: dict[str, dict] = {"CFS": {}, "OFS": {}}
    periods: dict[str, dict] = {"CFS": {}, "OFS": {}}    # (연, 월) → (period_end, fq)
    out = []
    i, n = 0, len(rows)
    while i < n:
        day = rows[i].rcept_dt
        while i < n and rows[i].rcept_dt == day:
            r = rows[i]
            ym = (r.period_end.year, r.period_end.month)
            state[r.fs_div][(r.account, ym)] = (r.value, r.value_q, r.months, r.fiscal_start)
            periods[r.fs_div][ym] = (r.period_end, r.fq)
            i += 1
        ym = max(list(periods["CFS"]) + list(periods["OFS"]))
        fs = "CFS" if ym in periods["CFS"] else "OFS"
        st = state[fs]
        period_end, fq = periods[fs][ym]
        prev_ym = (ym[0] - 1, ym[1])
        rec = {"corp_code": r.corp_code, "stock_code": r.stock_code, "rcept_dt": day,
               "period_end": period_end, "fq": fq, "fs_div": fs}
        for name, kind in kinds.items():
            cur = st.get((name, ym))
            prev = st.get((name, prev_ym))
            if kind == "stock":
                rec[name] = cur[0] if cur else NAN
                rec[f"{name}_yoy"] = growth(cur[0], prev[0]) if cur and prev else NAN
                continue
            ttm = NAN
            if cur:
                months, fiscal_start = cur[2], cur[3]
                if months == 12:
                    ttm = cur[0]
                elif months in (3, 6, 9) and prev and prev[2] == months and fiscal_start is not None:
                    last_fy_end = fiscal_start - timedelta(days=1)
                    fy = st.get((name, (last_fy_end.year, last_fy_end.month)))
                    if fy and fy[2] == 12:
                        ttm = fy[0] + cur[0] - prev[0]
            rec[f"{name}_ttm"] = ttm
            rec[f"{name}_q"] = cur[1] if cur else NAN
            rec[f"{name}_q_yoy"] = growth(cur[1], prev[1]) if cur and prev else NAN
        out.append(rec)
    return out


def build_events(panel: pd.DataFrame | None = None, save: bool = True) -> pd.DataFrame:
    kinds = account_kinds()
    if panel is None:
        panel = pd.read_parquet(PANEL)
    panel = panel.copy()
    for col in ("fs_div", "account"):
        panel[col] = panel[col].astype(str)
    for col in ("rcept_dt", "period_end", "fiscal_start"):
        panel[col] = pd.to_datetime(panel[col]).dt.date
    panel["fiscal_start"] = panel["fiscal_start"].astype(object).where(panel["fiscal_start"].notna(), None)
    panel["months"] = panel["months"].astype("float64")
    panel = panel[panel["account"].isin(kinds)]
    panel = panel.sort_values(["corp_code", "rcept_dt", "rcept_no"], kind="stable")
    records: list[dict] = []
    for _, grp in panel.groupby("corp_code", sort=False):
        records.extend(corp_events(list(grp.itertuples(index=False)), kinds))
    events = pd.DataFrame.from_records(records, columns=KEYS + field_names(kinds))
    events["fq"] = events["fq"].astype("Int64")
    if save:
        EVENTS.parent.mkdir(parents=True, exist_ok=True)
        tmp = EVENTS.with_suffix(".parquet.tmp")
        events.to_parquet(tmp, index=False, compression="zstd")
        tmp.replace(EVENTS)
    return events


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    events = build_events()
    log.info("완료: %d개사, 이벤트 %d행, 필드 %d개", events["corp_code"].nunique(), len(events),
             len(events.columns) - len(KEYS))


if __name__ == "__main__":
    main()
