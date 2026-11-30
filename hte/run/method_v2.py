"""방식 v2 (프로토콜 v2): 원인 분석(docs/analysis_root_cause.md) 뒤의 공통 코어 + 두 판.

    python -m hte.run.method_v2 --variant H --budget 200 --seed 10     # V2-H: 가설 → 템플릿
    python -m hte.run.method_v2 --variant B --budget 200 --seed 10     # V2-B: 템플릿 직접 제안 (가설 없음)

공통 코어 (config/v2.yaml)
- P1 적합도 = min(t_raw, t_resid). 최종 선택의 t 관문과 새로움 관문을 그대로 겨냥한다. 풀의 score가 이 적합도다
  (부모 선택·중복 제거·밴딧 보상·프롬프트). 시행 로그의 채우기 점수(v1 점수)는 그대로 둔다 (선택 절차는 v1과 같다).
- P2 국소 변이: 코드가 연산자 하나 또는 윈도우 슬롯 하나를 바꾼다 (LLM 없음). 밴딧의 네 번째 팔.
- P4 방향 자동 정렬 (학습 IC < 0이면 뒤집어 다시 평가), 카테고리 강제 없음 (초기화 순회·비중 상한 주입 제거).
- 그대로: G1 밴딧(변이·교차·새 제안), 활성 풀 중복 제거, 계통 선택, 금지 패턴, 반성 메모리, 진단 (+ '알려진 팩터' 유형).
두 판의 차이는 가설 단계뿐이다. B는 가설 대신 자리표시 가설(카테고리 other, 정보 유형 = 템플릿 필드)을 붙이고
변이·교차·새 제안을 템플릿으로 직접 요청한다 (방식 B의 프롬프트). H는 G1과 같은 가설 경로다 (정합성 검사 포함).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import time
from collections import Counter

import numpy as np
import pandas as pd

from ..config import ROOT, load_yaml
from ..data.panels import Panels
from ..eval.metrics import EvalData, nw_t
from ..eval.novelty import FactorLibrary
from ..eval.selection import adopted_signal, control_threshold
from ..eval.template_eval import evaluate_template
from ..eval.trials import TrialLog
from ..expr.evaluate import Evaluator
from ..expr.grammar import Grammar, Template
from ..expr.nodes import ExprError
from ..expr.ops import Ops
from ..gen.adaptive import TaskBandit, lineage_context, reward
from ..gen.diagnostics import Diagnoser, ReflectionMemory, diagnosis_text, most_similar
from ..gen.diversity import DiversityManager
from ..gen.evolve import LLMEvolverD, _forbidden_text
from ..gen.hypothesis import Hypothesis, LLMHypothesisGeneratorC, hypothesis_record
from ..gen.llm_template import LLMTemplateGeneratorB, _template_key
from ..gen.local import LocalMutator, Smoother, map_fills, map_fills_scaled
from ..gen.prompts import slots_to_text
from ..llm.client import LLM, LLMError

log = logging.getLogger("hte.method_v2")
RUNS_DIR = ROOT / "artifacts" / "runs"
DROP = ("template", "hypothesis", "reb_ranks", "similar", "pool_rk")
FIT_DESC = ("적합도가 높을수록 좋다. 적합도 = min(t, 알려진 팩터 제거 후 t). t는 학습+검증 8년 주간 순초과수익(비용 차감)의 "
            "Newey-West t, 제거 후 t는 소형주·비유동성·이익수익률·장부가/시총·저변동성·모멘텀·단기 반전을 날짜별로 회귀해 뺀 "
            "잔차 신호의 t(비용 전). 둘 다 1.65 이상이면 통과. 템플릿을 여러 번 채운 값.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["B", "H"], required=True)
    ap.add_argument("--budget", type=int, default=200)
    ap.add_argument("--hyp-per-round", type=int, default=3)
    ap.add_argument("--templates-per-hyp", type=int, default=2)
    ap.add_argument("--batch", type=int, default=6, help="B 초기화 요청당 템플릿 수")
    ap.add_argument("--children", type=int, default=3)
    ap.add_argument("--tournament", type=int, default=3)
    ap.add_argument("--min-fidelity", type=int, default=3)
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--role", default="primary")
    ap.add_argument("--model", default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--smooth", action="store_true", help="P3 평활화 팔을 켠다 (v2 둘째 단계)")
    ap.add_argument("--local-common", action="store_true",
                    help="P2 보강: 국소 변이 자식을 부모와 같은 채우기로 평가, 사용 조건 완화 (v2 셋째 단계)")
    ap.add_argument("--shared-init", action="store_true", help="v3: 초기화 LLM 응답을 기준 실행 기록에서 받는다")
    ap.add_argument("--corr-penalty", action="store_true", help="v3 첫 단계: 다른 계통과의 상관 감점")
    ap.add_argument("--pool-synergy", action="store_true", help="v3 둘째 단계: 풀 t 한계 기여 가점")
    ap.add_argument("--allow-retired", action="store_true",
                    help="운영 미사용 v3 기능(--corr-penalty, --pool-synergy)을 기존 보고 재현용으로 켠다 (config/final.yaml)")
    ap.add_argument("--init-rounds", type=int, default=None, help="스모크 테스트용 (기본은 v2.yaml)")
    args = ap.parse_args()
    if (args.corr_penalty or args.pool_synergy) and not args.allow_retired:
        ap.error("--corr-penalty/--pool-synergy는 2026-11-30 폐기됐다 (config/final.yaml, 최종 채택 V2B_d). "
                 "기존 v3 실행 재현에만 --allow-retired와 함께 쓴다")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    V = args.variant
    cfg, protocol, vcfg = load_yaml("eval.yaml"), load_yaml("protocol_v2.yaml"), load_yaml("v2.yaml")
    v3cfg = load_yaml("v3.yaml")
    gate = float(vcfg["fitness"]["gate_t"])
    run_id = args.run_id or f"V2{V}_s{args.seed}_{time.strftime('%Y%m%d_%H%M')}"
    out_dir = RUNS_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    g, panels = Grammar(), Panels.load()
    data = EvalData.build(panels)
    ev = Evaluator.from_panels(g, panels, rows=data.rows)
    ops = Ops(g.numeric["min_periods_ratio"], g.numeric["min_cs_count"])
    lib = FactorLibrary(g, ev, data, load_yaml(protocol["selection"]["novelty"]))
    llm = LLM.from_config(args.role, model=args.model, run_id=run_id)
    if args.shared_init:
        base = ROOT / "artifacts" / "llm_calls" / (v3cfg["shared_init"]["base_run"].format(seed=args.seed) + ".jsonl")
        log.info("공통 초기화: %s에서 응답 %d개", base.name, llm.load_replay(base))
    min_comb = cfg["min_fill_combinations"]
    tau, _, _ = control_threshold(protocol["control"]["runs"], args.budget, protocol["control"]["quantile_cap"])
    diag = Diagnoser(tau, protocol["selection"]["min_t"])
    memory = ReflectionMemory(diag.recent)
    v3 = args.shared_init or args.corr_penalty or args.pool_synergy
    mname = (f"V3{V}" + ("C" if args.corr_penalty else "") + ("P" if args.pool_synergy else "") if v3 else
             f"V2{V}" + ("S" if args.smooth else "") + ("L" if args.local_common else ""))
    local_min = vcfg["local_common" if args.local_common else "local"]["min_lineage_fitness"]
    fixed_fills: dict[int, list[dict]] = {}          # P2 보강: id(자식 템플릿) → 부모에서 옮긴 채우기
    trials = TrialLog(run_id, mname)
    bcfg = vcfg["bandit"] if args.smooth else {**vcfg["bandit"], "priors": {c: {a: v for a, v in pr.items() if a != "smooth"}
                                                                     for c, pr in vcfg["bandit"]["priors"].items()}}
    bandit = TaskBandit(np.random.default_rng(args.seed + 7919), bcfg)
    rng = np.random.default_rng(args.seed)
    rng_local = np.random.default_rng(args.seed + 3571)
    dm = DiversityManager(g, rng)
    local = LocalMutator(g, min_comb)
    smoother = Smoother(g, min_comb, vcfg["smooth"]) if args.smooth else None
    rng_smooth = np.random.default_rng(args.seed + 6007)
    init_rounds = vcfg["init_rounds"] if args.init_rounds is None else args.init_rounds

    cgen = LLMHypothesisGeneratorC(g, llm, templates_per_hypothesis=args.templates_per_hyp,
                                   min_combinations=min_comb, min_fidelity=args.min_fidelity)
    cgen.score_desc = FIT_DESC
    evo = LLMEvolverD(cgen) if V == "H" else None
    bgen = LLMTemplateGeneratorB(g, llm, min_combinations=min_comb) if V == "B" else None
    if bgen is not None:
        bgen.score_desc = FIT_DESC

    pool: list[dict] = []
    c_history: list[dict] = []                      # H: 가설 피드백
    b_history: list[dict] = []                      # B: 템플릿 피드백
    seen: set[str] = set()                          # H 키 (evolve·translate 형식) / B 키 (_template_key)
    lineage_best: dict[int, list[float]] = {}
    stats = Counter()
    hyp_file = (out_dir / "hypotheses.jsonl").open("a", encoding="utf-8")
    div_file = (out_dir / "diversity.jsonl").open("a", encoding="utf-8")

    def key_of(h: Hypothesis, t: Template) -> str:
        if V == "B":
            return _template_key(t)
        return f"{h.direction}|{t.text}|{json.dumps({k: s.allowed for k, s in sorted(t.slots.items())})}"

    def placeholder(t: Template, round_: int) -> Hypothesis:
        """B: 가설 대신 붙이는 자리표시 (카테고리 other, 정보 유형 = 템플릿 필드의 정보 유형, 방향 +)."""
        types = list(dict.fromkeys(g.fields[f]["info_type"] for s in t.slots.values() if s.kind == "field"
                                   for f in s.allowed))
        wins = [w for s in t.slots.values() if s.kind == "window" for w in s.allowed] + \
               [n.window for n in t.expr.walk() if n.window is not None]
        hz = "mid" if not wins else next((k for k in ("short", "mid", "long") if max(wins) <= max(g.scales[k])), "long")
        h = Hypothesis(cgen.next_id, "(가설 없음: 템플릿 직접 제안)", "", "other", "B", types, "+", hz, round_)
        cgen.next_id += 1
        return h

    def fit(p):
        return p["score"] if p["score"] == p["score"] else -np.inf

    def fitness(h, t, r):
        exprs = []
        for f in r.get("fills") or []:
            if f["score"] == f["score"]:
                try:
                    exprs.append(g.fill(t, f["fill"]).text)
                except ExprError:
                    pass
        if not exprs:
            return np.nan, np.nan, None
        sig = adopted_signal(exprs, g, ev, ops)
        if h.sign == -1:
            sig = -sig
        return float(r.get("t_median", np.nan)), float(lib.evaluate(sig)["t"]), sig

    def pool_t(arrs) -> float:
        """v3 풀 시너지: 리밸런싱일 순위 배열들의 평균 신호 → 학습+검증 순초과수익 NW t."""
        full = np.full(data.shape, np.nan, dtype=np.float32)
        with np.errstate(invalid="ignore"):
            full[lib.rows] = np.nanmean(np.stack(arrs), axis=0) if len(arrs) > 1 else arrs[0]
        ser = []
        for seg in ("train", "valid"):
            _, s_ = data.metrics(full, seg, return_series=True)
            if s_ is not None:
                ser.append(s_["excess_net"].to_numpy())
        return nw_t(np.concatenate(ser), data.cfg["nw_lags"]) if ser else np.nan

    def run_eval(h, t, round_, **extra):
        if id(t) in fixed_fills:
            extra["fills"] = fixed_fills[id(t)]
            extra["common_fills"] = True
        return evaluate_template(t, g, ev, data, cfg, rng, trials, max_fills=args.budget - trials.n, sign=h.sign,
                                 details=True, round=round_, model=llm.model, hypothesis=hypothesis_record(h), **extra)

    def evaluate(h, t, fidelity, op, parents, round_, rationale=""):
        extra = {"fidelity": fidelity, "op": op, "parents": parents}
        try:
            r = run_eval(h, t, round_, **extra)
        except ExprError as e:
            log.warning("템플릿 평가 실패, 건너뛴다: %s (%s)", t.text, e)
            return None
        if not r.get("n_fills"):
            return None
        flipped = False
        if vcfg["auto_orient"] and r.get("ic_train", np.nan) < 0 and trials.n < args.budget:   # P4: 학습 IC만 본다
            h = dataclasses.replace(h, id=cgen.next_id, direction="-" if h.direction == "+" else "+",
                                    statement="[방향 자동 반전] " + h.statement)
            cgen.next_id += 1
            r2 = run_eval(h, t, round_, **extra, auto_flip=True)
            if r2.get("n_fills"):
                r, flipped = r2, True
                stats["flipped"] += 1
        t_raw, t_res, sig = fitness(h, t, r)
        f = min(t_raw, t_res) if np.isfinite(t_raw) and np.isfinite(t_res) else np.nan
        lineage = pool[parents[0]]["lineage"] if parents else len(pool)
        base_f, adj, adj_text = f, 0.0, ""
        rk = lib.ops.rank(sig.astype(np.float64))[lib.rows].astype(np.float32) if (args.pool_synergy and sig is not None) else None
        if args.corr_penalty and np.isfinite(f):
            others = [p for p in dm.active if p["lineage"] != lineage and p.get("fit_base", -np.inf) >= f]   # 나보다 나쁜 개체와 닮은 것은 벌하지 않는다
            rho, _ = most_similar(r["reb_ranks"], others)
            c = v3cfg["corr_penalty"]
            adj = -c["coef"] * max(0.0, rho - c["floor"])
            adj_text = f"; 더 나은 다른 계통 개체와의 최대 상관 {rho:.2f} → 감점 {adj:+.2f}"
            stats["corr_penalized"] += adj < 0
        if args.pool_synergy and np.isfinite(f) and rk is not None:
            c = v3cfg["pool_synergy"]
            P = sorted([p for p in dm.active if p.get("fit_base", -np.inf) >= gate and p.get("pool_rk") is not None],
                       key=lambda p: -p["fit_base"])[:c["top_k"]]
            if P:
                t0_ = pool_t([p["pool_rk"] for p in P])
                t1_ = pool_t([p["pool_rk"] for p in P] + [rk])
                delta = float(np.clip(t1_ - t0_, -c["cap"], c["cap"])) if np.isfinite(t0_) and np.isfinite(t1_) else 0.0
                adj = c["coef"] * delta
                adj_text = f"; 풀(통과 개체 {len(P)}개) t {t0_:+.2f} → 이 후보를 넣으면 {t1_:+.2f}, 가점 {adj:+.2f}"
                stats["synergy_scored"] += 1
        if np.isfinite(f):
            f = f + adj
        ind = {**r, "score_v1": r["score"], "score": f, "fit_base": base_f, "fit_adj": adj, "pool_rk": rk,
               "t_raw": t_raw, "t_resid": t_res, "flipped": flipped,
               "id": len(pool), "round": round_, "op": op, "parents": parents, "hypothesis": h, "template": t,
               "slots_text": slots_to_text({k: s.spec for k, s in t.slots.items()}), "fidelity": fidelity,
               "rationale": rationale}
        ind["fitness_text"] = (f"적합도 {f:+.2f} = min(t {t_raw:+.2f}, 알려진 팩터 제거 후 t {t_res:+.2f}){adj_text}; "
                               f"v1 점수(min(IR 학습, IR 검증)) {r['score']:+.2f}") if np.isfinite(f) else "적합도 없음"
        ind["lineage"] = lineage
        ind["max_corr"], ind["similar"] = most_similar(r["reb_ranks"], pool)
        known = np.isfinite(t_raw) and np.isfinite(t_res) and t_raw >= gate and t_res < gate   # 기본 적합도 기준
        ind["failure"] = "known_factor" if known else diag.classify(r, ind["max_corr"])
        pool.append(ind)
        memory.add(ind)
        ind["dedupe"] = dm.add(ind)
        c_history.append({"hypothesis_id": h.id, "hypothesis_brief": h.brief(), "score": f})
        b_history.append({"template": t.text, "slots": {k: s.spec for k, s in t.slots.items()}, "score": f})
        hyp_file.write(json.dumps({**hypothesis_record(h), "individual": ind["id"], "op": op, "parents": parents,
                                   "flipped": flipped}, ensure_ascii=False) + "\n")
        return ind

    # ------------------------------------------------------------ 생성 (판별)
    def safe(fn, empty):
        """2026-11-29 (Qwen 재현): 재시도 뒤에도 실패한 LLM 호출은 그 요청만 버린다 (호출 쪽은 빈 결과를 실패로 처리한다).
        DeepSeek 실행에서는 이런 실패가 없었다."""
        def wrapped(*a, **k):
            try:
                return fn(*a, **k)
            except LLMError as e:
                log.warning("LLM 호출 실패, 이 요청을 건너뛴다 (%s): %s", fn.__name__, e)
                stats["llm_fail"] += 1
                return empty
        return wrapped

    def propose_new(round_, seed, n_hyp=1) -> list[tuple]:
        """새 제안 (초기화·새 제안 팔). 반환: [(h, t, fidelity, op, parents)]"""
        if V == "H":
            _, pairs = cgen.round(n_hyp, c_history, seen, round_, None, seed=seed)
            return [(p.hypothesis, p.template, p.fidelity, "init" if round_ <= init_rounds else "inject", []) for p in pairs]
        n = args.batch if round_ <= init_rounds else 1
        forb = dm.forbidden()
        ts = bgen.generate(n, b_history, seen, seed=seed, extra_check=lambda t: dm.check_forbidden(t.expr, forb))
        return [(placeholder(t, round_), t, None, "init" if round_ <= init_rounds else "inject", []) for t in ts]

    def b_child(user, parents, op, round_, seed):
        forb = dm.forbidden()
        ts = bgen.generate(1, b_history, seen, seed=seed, user=user + _forbidden_text(forb),
                           extra_check=lambda t: dm.check_forbidden(t.expr, forb), tag=op)
        return [(placeholder(t, round_), t, None, op, [p["id"] for p in parents]) for t in ts[:1]]

    def mutate(p, round_, seed, forb, check):
        if V == "H":
            c = evo.mutate(p, memory.text(), round_, seen, seed, forb, check)
            return c
        user = (f"부모 템플릿의 진단:\n{diagnosis_text(p)}\n\n{memory.text()}\n\n"
                "이 템플릿을 고친 템플릿 1개를 만들어라. 진단의 실패 유형을 고치되, 성과가 좋은 부분은 유지하라.")
        return b_child(user, [p], "mutate", round_, seed)

    def crossover(p1, p2, round_, seed, forb, check):
        if V == "H":
            return evo.crossover(p1, p2, memory.text(), round_, seen, seed, forb, check)
        user = (f"부모 1의 진단:\n{diagnosis_text(p1)}\n\n부모 2의 진단:\n{diagnosis_text(p2)}\n\n{memory.text()}\n\n"
                "두 템플릿에서 성과가 좋은 부분을 결합한 템플릿 1개를 만들어라.")
        return b_child(user, [p1, p2], "crossover", round_, seed)

    def local_child(p, forb, mut=None, r=None):
        mut, r = mut or local, r or rng_local
        h = p["hypothesis"]

        def accept(v):
            if key_of(h, v) in seen:
                return False
            try:
                dm.check_forbidden(v.expr, forb)
                if V == "H":
                    cgen._check_rules(h, v)
            except ExprError:
                return False
            return True
        res = mut.mutate(p["template"], r, accept)
        if res is None:
            return None
        desc, v = res
        seen.add(key_of(h, v))
        if args.local_common and mut is local:
            pf = [f["fill"] for f in p.get("fills") or [] if isinstance(f.get("fill"), dict)]
            fixed_fills[id(v)] = (map_fills_scaled(p["template"], pf, v) if desc.startswith("window:")
                                  else map_fills(pf, v))
        return (h, v, p.get("fidelity"), "smooth" if mut is smoother else "local", [p["id"]], desc)

    def smooth_parent(L):
        """P3: 계통 L의 활성 개체 중 평활화 대상 (비용 전 효과가 있고 비용 손실이 큰 개체)에서 비용 전 학습 IR 최고."""
        cands = [p for p in dm.active if p["lineage"] == L and smoother.eligible(p)]
        return max(cands, key=lambda p: p["ir_gross_train"]) if cands else None

    propose_new, mutate, crossover = safe(propose_new, []), safe(mutate, None), safe(crossover, None)
    fidelity = safe(cgen.fidelity, [])

    # ------------------------------------------------------------ 루프
    t_start, round_, best_hist = time.time(), 0, []
    while trials.n < args.budget:
        round_ += 1
        seed = args.seed * 1000 + round_
        llm.replay_on = args.shared_init and round_ <= init_rounds
        if round_ <= init_rounds or not dm.active:          # 초기화: 카테고리 강제 없음 (P4)
            for c in propose_new(round_, seed, args.hyp_per_round):
                if trials.n >= args.budget:
                    break
                evaluate(*c, round_)
            kind = "초기화"
        else:
            forb = dm.forbidden()
            check = lambda e: dm.check_forbidden(e, forb)
            act_median = float(np.median([fit(p) for p in dm.active if np.isfinite(fit(p))] or [np.nan]))
            children = []                                    # (평가 인자 튜플, 맥락, 행동, 기준)
            h_children = []                                  # H의 LLM 자식 (정합성 채점)
            for i in range(args.children):
                L = dm.pick_lineage()
                ctx = lineage_context(lineage_best, L, bandit.window)
                multi = len({p["lineage"] for p in dm.active}) >= 2
                allowed = ["mutate", "inject"] + (["crossover"] if multi else [])
                if max(lineage_best.get(L, [-np.inf])[-1:] or [-np.inf]) >= local_min:
                    allowed.append("local")
                sp = smooth_parent(L) if smoother is not None else None
                if sp is not None:
                    allowed.append("smooth")
                a = bandit.choose(ctx, tuple(allowed))
                stats[f"choose:{a}"] += 1
                s_i = seed + 17 * i
                if a == "smooth":
                    c = local_child(sp, forb, smoother, rng_smooth)
                    if c is None:
                        bandit.update(ctx, a, False)
                        continue
                    children.append((c[:5], ctx, a, fit(sp), c[5]))
                elif a == "local":
                    p = dm.pick_parent(args.tournament, lineage=L)
                    c = local_child(p, forb)
                    if c is None:
                        bandit.update(ctx, a, False)
                        continue
                    children.append((c[:5], ctx, a, fit(p), c[5]))
                elif a == "inject":
                    new = propose_new(round_, s_i)
                    if not new:
                        bandit.update(ctx, a, False)
                    children += [(c, ctx, a, act_median, "") for c in new[:1]]
                elif a == "crossover":
                    p1 = dm.pick_parent(args.tournament, lineage=L)
                    p2 = dm.pick_parent(args.tournament, exclude_lineage=L)
                    out = crossover(p1, p2, round_, s_i, forb, check) if p2 else None
                    ref = max(fit(p1), fit(p2)) if p2 else fit(p1)
                    if not out:
                        bandit.update(ctx, a, False)
                    elif V == "H":
                        h_children.append((out, ctx, a, ref))
                    else:
                        children.append((out[0], ctx, a, ref, ""))
                else:
                    p = dm.pick_parent(args.tournament, lineage=L)
                    out = mutate(p, round_, s_i, forb, check)
                    if not out:
                        bandit.update(ctx, a, False)
                    elif V == "H":
                        h_children.append((out, ctx, a, fit(p)))
                    else:
                        children.append((out[0], ctx, a, fit(p), ""))
            if h_children:                                   # H: 정합성 미달 자식은 평가하지 않는다 (G1과 같음)
                scored = fidelity([(c.hypothesis, c.template) for c, *_ in h_children], seed)
                keep = {id(p.template): p.fidelity for p in scored}
                for c, ctx, a, ref in h_children:
                    if id(c.template) in keep:
                        children.append(((c.hypothesis, c.template, keep[id(c.template)], c.op, c.parents), ctx, a, ref,
                                         c.rationale))
                    else:
                        bandit.update(ctx, a, False)
            for c, ctx, a, ref, note in children:
                if trials.n >= args.budget:
                    break
                ind = evaluate(*c, round_, note)
                ok = ind is not None and reward(ind["score"], ref)
                bandit.update(ctx, a, ok)
                if ind is not None:
                    ind["bandit"] = {"ctx": ctx, "action": a, "ref": ref}
            kind = "진화"
        best = max((fit(p) for p in pool), default=-np.inf)
        best_hist.append(best)
        for L in {p["lineage"] for p in pool}:
            lineage_best.setdefault(L, []).append(max(fit(p) for p in pool if p["lineage"] == L))
        dmet = dm.metrics()
        div_file.write(json.dumps({"round": round_, "trials": trials.n, "forbidden": dm.forbidden(), **dmet,
                                   "bandit": bandit.posterior_means()}, ensure_ascii=False) + "\n")
        div_file.flush()
        n_gate = sum(1 for p in pool if fit(p) >= gate)
        log.info("라운드 %d %s: 개체 %d (활성 %d, 계통 %d), 시행 %d/%d, 최고 적합도 %.2f, 적합도≥%.2f %d개, LLM $%.4f",
                 round_, kind, len(pool), dmet["active"], dmet["lineages"], trials.n, args.budget, best, gate, n_gate,
                 llm.totals["cost"])
        pd.DataFrame([{k: v for k, v in p.items() if k not in DROP} | {
            "template": p["template"].text, "category": p["hypothesis"].category,
            "hypothesis_brief": p["hypothesis"].brief(), "similar_id": p["similar"]["id"] if p["similar"] else None,
            "fills": json.dumps(p.get("fills"), ensure_ascii=False, default=str),
            "yearly": json.dumps(p.get("yearly")), "dedupe": json.dumps(p.get("dedupe")),
            "bandit": json.dumps(p.get("bandit"))} for p in pool]).to_parquet(out_dir / "templates.parquet", index=False)
        if round_ > 200:
            raise RuntimeError("라운드가 너무 많다 (유효한 자식을 거의 만들지 못한다)")
    hyp_file.close()
    div_file.close()

    summary = {"run_id": run_id, "method": mname, "variant": V, "smooth_arm": bool(args.smooth), "local_common": bool(args.local_common), "v2_config_version": vcfg["version"],
               "model": llm.model, "seed": args.seed, "budget": args.budget, "trials": trials.n, "individuals": len(pool),
               "rounds": round_, "threshold": tau, "gate_t": gate,
               "fitness_pass": sum(1 for p in pool if fit(p) >= gate),
               "t_raw_pass": sum(1 for p in pool if p["t_raw"] >= gate),
               "known_factor": sum(1 for p in pool if p["failure"] == "known_factor"),
               "flipped": stats["flipped"], "local": local.stats, "llm_fail": stats["llm_fail"],
               "v3": {"shared_init": bool(args.shared_init), "replay": llm.replay_stats, "corr_penalty": bool(args.corr_penalty),
                      "pool_synergy": bool(args.pool_synergy), "corr_penalized": stats["corr_penalized"],
                      "synergy_scored": stats["synergy_scored"],
                      "fit_base_pass": sum(1 for p in pool if p["fit_base"] >= gate)} if v3 else None,
               "smooth": smoother.stats if smoother else None,
               "choices": {k[7:]: v for k, v in stats.items() if k.startswith("choose:")},
               "ops": dict(Counter(p["op"] for p in pool)), "failures": dict(Counter(p["failure"] for p in pool)),
               "bandit": {"posterior": bandit.posterior_means(),
                          "success_rate": {f"{c}/{a}": round(float(np.mean([h["success"] for h in bandit.history
                                                                            if h["ctx"] == c and h["action"] == a])), 3)
                                           for c, a in {(h["ctx"], h["action"]) for h in bandit.history}}},
               "diversity": dm.metrics(), "seconds_total": round(time.time() - t_start, 1),
               "llm": {k: round(v, 6) if isinstance(v, float) else v for k, v in llm.totals.items()},
               "gen_evo": {k: v for k, v in evo.stats.items() if k != "errors"} if evo else None,
               "gen_b": dataclasses.asdict(bgen.stats) | {"errors": bgen.stats.errors[:10]} if bgen else None,
               "best_fitness": max((fit(p) for p in pool), default=None)}
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float),
                                          encoding="utf-8")
    log.info("완료 → %s\n%s", out_dir, json.dumps({k: summary[k] for k in ("trials", "individuals", "fitness_pass",
                                                                         "t_raw_pass", "known_factor", "flipped", "local",
                                                                         "choices", "ops", "llm", "best_fitness")},
                                                   ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
