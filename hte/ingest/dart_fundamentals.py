"""[1] XBRL 사실 테이블 → 표준 계정 재무 패널 (시점 기준).

data/clean/dart_facts/{corp_code}.parquet을 읽어 data/clean/fundamentals.parquet을 만든다.

한 행 = "접수일(rcept_dt)부터 이 회계기간·계정의 값은 이것으로 알려져 있다":
    corp_code, stock_code, fs_div, account, kind, fiscal_start, period_end, fq, months,
    rcept_no, rcept_dt, own_filing, value, value_q, q_source, concept

- value: 시점 값(stock)은 기말 잔액, 기간 값(flow)은 회계연도 시작부터의 누적.
- value_q: 기간 값의 분기 값. q_source가 어떻게 얻었는지 알려준다.
    cum      1분기라서 누적이 곧 분기 값
    reported 보고서에 직접 실린 3개월 값 (반기·3분기 보고서의 손익 항목)
    diff     이번 누적 − 직전 분기 누적. 그 접수일에 알려져 있던 버전끼리 뺀다 (현금흐름, 4분기)
  직전 분기 누적이 없으면 비어 있다.
  나중 보고서가 앞 분기 수치를 재작성하면서 앞 보고서를 정정하지 않는 경우가 있어,
  실린 3개월 값이 있으면 그것을 우선한다.
- 정정본은 새 행이다. 직전 분기 보고서가 정정돼 분기 값이 바뀌면 그 정정본의 접수번호·접수일로
  행이 하나 더 생긴다 (own_filing=False).
- 각 보고서에서 그 보고서의 당기 값만 쓴다. 전기 비교 수치는 쓰지 않는다.
- 연결(CFS)과 별도(OFS)를 모두 담는다. 어느 쪽을 쓸지는 필드 단계에서 정한다.
- 매번 전체를 다시 만든다.

실행: python -m hte.ingest.dart_fundamentals [--workers 6]
"""
from __future__ import annotations

import argparse
import logging
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

from .paths import ACCOUNTS_YAML, CLEAN

log = logging.getLogger("dart_fundamentals")
FACTS_DIR = CLEAN / "dart_facts"
OUT = CLEAN / "fundamentals.parquet"

REPORT_YM_RE = re.compile(r"\((\d{4})\.(\d{2})\)")
LABEL_PREFIX_RE = re.compile(r"^[\s\dIVXivxⅠ-Ⅻ]+[.\)]")
MAX_FISCAL_DAYS = 380

COLUMNS = ["corp_code", "stock_code", "fs_div", "account", "kind", "fiscal_start", "period_end",
           "fq", "months", "rcept_no", "rcept_dt", "own_filing", "value", "value_q", "q_source", "concept"]


def load_accounts() -> dict:
    spec = yaml.safe_load(ACCOUNTS_YAML.read_text(encoding="utf-8"))["accounts"]
    for acc in spec.values():
        acc["label_re"] = re.compile(acc["label"]) if acc.get("label") else None
    return spec


def norm_label(label: str) -> str:
    return LABEL_PREFIX_RE.sub("", label).replace(" ", "").replace("　", "")


def select_versions(df: pd.DataFrame, accounts: dict) -> pd.DataFrame:
    """사실 테이블 → 공시(접수번호)별 표준 계정 값. 한 (공시, 연결/별도, 계정)에 한 행."""
    ym = df["report_nm"].astype(str).str.extract(REPORT_YM_RE)
    end = pd.to_datetime(df["period_end"])
    df = df[(end.dt.year == pd.to_numeric(ym[0])) & (end.dt.month == pd.to_numeric(ym[1]))].copy()
    if df.empty:
        return pd.DataFrame()
    df["concept"] = df["concept"].astype(str)
    df["ctx"] = df["ctx"].astype(str)
    df["fs_div"] = df["fs_div"].astype(str)
    df["period_start"] = pd.to_datetime(df["period_start"])
    df["period_end"] = pd.to_datetime(df["period_end"])

    # 공시별 회계연도 시작일: 당기 기간 값 중 가장 이른 시작일 (1년 이내)
    flows = df[df["period_start"].notna()]
    flows = flows[(flows["period_end"] - flows["period_start"]).dt.days <= MAX_FISCAL_DAYS]
    fiscal_start = flows.groupby(["rcept_no", "fs_div"])["period_start"].min().rename("fiscal_start")
    df = df.join(fiscal_start, on=["rcept_no", "fs_div"])

    # 계정 후보: 표준 계정(우선순위 0..), 없으면 라벨이 맞는 회사 자체 계정(우선순위 100)
    by_concept: dict[str, list[tuple[str, int]]] = {}
    for name, acc in accounts.items():
        for prio, concept in enumerate(acc["concepts"]):
            by_concept.setdefault(concept, []).append((name, prio))
    parts = []
    std = df[df["concept"].isin(by_concept)]
    for concept, targets in by_concept.items():
        sub = std[std["concept"] == concept]
        for name, prio in targets:
            if len(sub):
                parts.append(sub.assign(account=name, prio=prio))
    ent = df[df["concept"].str.startswith("entity:") & df["label_ko"].notna()]
    if len(ent):
        labels = ent["label_ko"].astype(str).map(norm_label)
        for name, acc in accounts.items():
            if acc["label_re"] is not None:
                hit = ent[labels.map(lambda s, r=acc["label_re"]: r.fullmatch(s) is not None)]
                if len(hit):
                    parts.append(hit.assign(account=name, prio=100))
    if not parts:
        return pd.DataFrame()
    cand = pd.concat(parts, ignore_index=True)
    cand["kind"] = cand["account"].map(lambda a: accounts[a]["kind"])
    is_stock = cand["kind"] == "stock"

    # 보고서에 직접 실린 3개월 값 (반기·3분기 보고서의 손익 항목). 회계연도 시작일보다 늦게 시작한다.
    days = (cand["period_end"] - cand["period_start"]).dt.days
    rep = cand[~is_stock & (cand["period_start"] > cand["fiscal_start"]) & days.between(80, 100)]
    rep = rep.sort_values(["rcept_no", "fs_div", "account", "prio"]) \
             .drop_duplicates(["rcept_no", "fs_div", "account"], keep="first")
    rep = rep.set_index(["rcept_no", "fs_div", "account"])["value"].rename("value_q_rep")

    ok = (is_stock & cand["period_start"].isna()) | \
         (~is_stock & cand["period_start"].notna() & (cand["period_start"] == cand["fiscal_start"]))
    cand = cand[ok].copy()
    # 같은 기간이 누적(A)·3개월(Q) context로 두 번 나오면 누적 쪽을 쓴다
    cand["not_cum"] = ~cand["ctx"].str.endswith(("A", "FY"))
    cand = cand.sort_values(["rcept_no", "fs_div", "account", "prio", "not_cum"])
    cand = cand.drop_duplicates(["rcept_no", "fs_div", "account"], keep="first")

    months = ((cand["period_end"].dt.year - cand["fiscal_start"].dt.year) * 12
              + cand["period_end"].dt.month - cand["fiscal_start"].dt.month + 1)
    cand["months"] = months.astype("Int64")
    cand["fq"] = (months / 3).round().astype("Int64")
    cand = cand.join(rep, on=["rcept_no", "fs_div", "account"])
    return cand[["corp_code", "stock_code", "fs_div", "account", "kind", "fiscal_start", "period_end",
                 "fq", "months", "rcept_no", "rcept_dt", "value", "value_q_rep", "concept"]]


def quarterly_log(versions: pd.DataFrame) -> list[tuple]:
    """기간 값 버전들 → 분기 값 상태 변경 기록. 접수 순서대로 그때 알려진 누적끼리 뺀다."""
    out = []
    versions = versions.sort_values(["fs_div", "account", "fiscal_start", "rcept_dt", "rcept_no"])
    for (fs_div, account, fiscal_start), grp in versions.groupby(
            ["fs_div", "account", "fiscal_start"], sort=False):
        latest: dict[int, tuple] = {}     # fq -> 가장 최근 버전 행
        last_q: dict[int, float | None] = {}
        for row in grp.itertuples(index=False):
            k = row.fq
            latest[k] = row
            for target in (k, k + 1):
                cur = latest.get(target)
                if cur is None:
                    continue
                if target == 1:
                    q, src = cur.value, "cum"
                elif cur.value_q_rep == cur.value_q_rep:   # NaN이 아니면 보고서에 실린 3개월 값
                    q, src = cur.value_q_rep, "reported"
                else:
                    prev = latest.get(target - 1)
                    q, src = (cur.value - prev.value, "diff") if prev is not None else (None, None)
                own = target == k
                if not own and (src != "diff" or q == last_q.get(target)):
                    continue
                last_q[target] = q
                out.append((cur.corp_code, cur.stock_code, fs_div, account, "flow", fiscal_start,
                            cur.period_end, target, cur.months, row.rcept_no, row.rcept_dt, own,
                            cur.value, q, src, cur.concept))
    return out


def build_corp(path: Path) -> pd.DataFrame | None:
    accounts = load_accounts()
    df = pd.read_parquet(path)
    if df.empty:
        return None
    ver = select_versions(df, accounts)
    if ver.empty:
        return None
    stocks = ver[ver["kind"] == "stock"].assign(own_filing=True, value_q=float("nan"), q_source=None)
    flows = ver[(ver["kind"] == "flow") & ver["fq"].notna()]
    flow_rows = pd.DataFrame.from_records(quarterly_log(flows), columns=COLUMNS)
    out = pd.concat([stocks[COLUMNS], flow_rows], ignore_index=True)
    out["value_q"] = out["value_q"].astype("float64")
    return out


def build_all(workers: int = 6) -> dict:
    paths = sorted(FACTS_DIR.glob("*.parquet"))
    if workers <= 1:
        frames = [build_corp(p) for p in paths]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            frames = list(pool.map(build_corp, paths, chunksize=8))
    frames = [f for f in frames if f is not None and len(f)]
    if not frames:
        return {"corps": 0, "rows": 0}
    out = pd.concat(frames, ignore_index=True)
    for col in ("fiscal_start", "period_end"):
        out[col] = pd.to_datetime(out[col]).dt.date
    out["fq"] = out["fq"].astype("Int64")
    out["months"] = out["months"].astype("Int64")
    for col in ("fs_div", "account", "kind", "q_source", "concept"):
        out[col] = out[col].astype("category")
    out = out.sort_values(["corp_code", "fs_div", "account", "period_end", "rcept_dt", "rcept_no"])
    tmp = OUT.with_suffix(".parquet.tmp")
    out.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(OUT)
    return {"corps": out["corp_code"].nunique(), "filings": out["rcept_no"].nunique(), "rows": len(out)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    log.info("완료: %s", build_all(args.workers))


if __name__ == "__main__":
    main()
