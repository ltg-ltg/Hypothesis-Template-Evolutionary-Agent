"""방식 G 실행: E + 적응형 정책 (config/adaptive.yaml). 사다리로 하나씩 켠다.

    python -m hte.run.method_g --budget 200 --seed 0 --task-bandit        # G1 = E + 작업 선택
    python -m hte.run.method_g --budget 200 --seed 0 --task-bandit --replan   # G2 = G1 + 실패 원인 기반 재계획
    python -m hte.run.method_g --budget 200 --seed 0 --task-bandit --replan --budget-alloc   # G3 = G2 + 예산 배분
    python -m hte.run.method_g --budget 200 --seed 0 --task-bandit --staged-k   # H1 = G1 + 단계별 K (5단계)
    python -m hte.run.method_g --budget 200 --seed 0 --task-bandit --proposal-div   # H2 = G1 + 제안 단계 다양성
    python -m hte.run.method_g --budget 200 --seed 0 --task-bandit --freeform       # H3 = G1 + 자유 형식 경로

G1 (작업 선택): E의 고정 규칙(라운드마다 변이 2 + 교차 1, 정체 시 새 가설)을 밴딧으로 바꾼다.
    자식 자리마다 계통을 고르고(E와 같은 계통 가중), 그 계통의 최근 개선 여부로 맥락을 정한 뒤
    맥락별 톰슨 샘플링으로 변이·교차·새 가설 중 하나를 고른다. 자식 점수로 보상(성공/실패)을 준다.
    카테고리 비중 초과 시 새 가설 주입(E의 다양성 장치)은 그대로 둔다.

G2 (재계획): 밴딧이 변이를 고르면 계통 안에서 부모를 먼저 고르고, 부모의 실패 유형으로 실제 행동을 정한다
    (config/adaptive.yaml의 replan). 무효과 → 새 가설, 상관 높음 → 다른 계통과 교차,
    부호 불일치·회전율·과적합·슬롯 불안정 → 고칠 단계(target)를 고정한 변이 + 자식 검사(코드).
    약함·통과는 G1과 같다. 밴딧은 실제로 한 행동으로 갱신한다.

G3 (예산 배분, config/adaptive.yaml의 budget): 진화 라운드의 자식 자리를 활용·탐색으로 나눈다.
    탐색 자리 수 = round(자식 수 × 비율), 비율은 기본 0.34, 전체 정체(최고 점수가 stagnation 라운드 그대로)면 0.67.
    탐색 자리는 새 가설 계통이고 카테고리는 활성 풀에서 가장 적은 것 (카테고리 쿼터; E의 카테고리 초과 주입도 탐색 자리로 센다).
    활용 자리는 밴딧이 변이·교차 중에서 고른다 (밴딧의 새 가설 팔은 쓰지 않는다). G2 재계획은 그대로.
    계통 종료: 마지막 개선 이후 계통 최고를 못 넘은 자식이 연속 3개이고 계통 최고가 τ 미만이면 부모로 고르지 않는다.
    G2 슬롯 불안정 규칙의 결함 보완: 부모 조합 수를 줄일 수 없으면 '줄이기' 검사 없이 슬롯 변이만 강제한다.

H1 (단계별 K, config/longrun.yaml의 staged_k): 5단계는 G1 위에 쌓는다 (G2·G3는 쓰지 않는다).
    템플릿마다 먼저 3번 채우고, 그 중앙값이 τ 이상이면 8번까지 더 채운다. 점수는 모든 채우기의 중앙값.
    τ 판정은 항상 8번 채운 중앙값으로 한다 (E·G의 5번보다 엄격). 떨어지는 템플릿은 3번만 써서 예산을 아낀다.

H2 (제안 단계 다양성, hte/gen/proposal.py): G1 위 (H1은 쓰지 않는다). 초기화 뒤 새 가설을 제안할 때마다
    (밴딧의 새 가설, E의 카테고리 초과 주입) 목표를 준다: 활성 풀에서 가장 적은 카테고리 + 아직 함께 쓴 적 없는
    정보 유형 쌍. 가설과 템플릿이 목표를 따르는지 코드가 검사하고, 가설이 어기면 한 번 다시 요청한다.

H3 (자유 형식 경로, hte/gen/freeform.py, config/longrun.yaml의 freeform): G1 위 (H1·H2는 쓰지 않는다).
    진화 라운드에서 자유 형식 시행이 누적 시행의 budget_share(15%) 미만이고 활성 풀의 자유 형식 비율이
    pool_share_max 미만이면 마지막 자식 자리 하나를 자유 형식 생성에 쓴다 (밴딧 밖 자리).
    LLM이 숫자 윈도우까지 쓴 완성 수식을 내고, 원래 수식 + 윈도우 ±1~2 섭동 변형 4개의 중앙값으로 점수를 낸다.
    진단·통과 판정은 자유 형식 대조군 기준(τ_ff)으로 한다. 자유 형식 개체는 활성 풀(중복 판정·다양성·금지 패턴·
    카테고리 비중)에 들어가지만 부모가 되지 않는다. 최종 선택의 상한은 protocol.yaml selection.freeform_max_selected.

아래는 E의 설명이다.

D와 다른 점 (config/diversity.yaml, 통과 판정은 그대로)
- 활성 풀: 신호 상관 |ρ| ≥ 0.7이면 점수가 낮은 쪽을 뺀다. 빠진 개체는 기록·반성 메모리에 남고 부모가 되지 않는다.
- 부모 선택: 계통을 먼저 고르고(순위 가중 ÷ √계통 크기) 그 안에서 토너먼트. 토너먼트 점수는 구조 유사도 감점.
- 교차의 두 번째 부모는 다른 계통에서. 라운드마다 교차 1개를 항상 둔다.
- 자주 나온 부분 트리(깊이 2 이상) 상위 3개를 변이·교차에서 금지 (코드가 검사).
- 새 가설 주입(변이 하나를 대체): 정체(최고 점수가 3라운드 동안 그대로)이거나 한 카테고리가 30%를 넘을 때.
  카테고리 초과면 가장 적은 카테고리로 지정한다.
초기화는 C·D와 같다.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from collections import Counter

import numpy as np
import pandas as pd

from ..config import ROOT, load_yaml
from ..data.panels import Panels
from ..eval.metrics import EvalData
from ..eval.selection import control_threshold
from ..eval.template_eval import evaluate_expr, evaluate_template
from ..eval.trials import TrialLog
from ..expr.evaluate import Evaluator
from ..expr.grammar import Grammar
from ..expr.nodes import ExprError
from ..gen.adaptive import TaskBandit, lineage_context, reward
from ..gen.diagnostics import Diagnoser, ReflectionMemory, most_similar
from ..gen.diversity import DiversityManager
from ..gen.evolve import LLMEvolverD
from ..gen.freeform import FreeformGenerator
from ..gen.proposal import ProposalTargeter
from ..gen.replan import Replanner
from ..gen.hypothesis import LLMHypothesisGeneratorC, hypothesis_record
from ..gen.prompts import slots_to_text
from ..llm.client import LLM

log = logging.getLogger("hte.method_g")
RUNS_DIR = ROOT / "artifacts" / "runs"
DROP = ("template", "hypothesis", "reb_ranks", "similar")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=200)
    ap.add_argument("--hyp-per-round", type=int, default=3)
    ap.add_argument("--templates-per-hyp", type=int, default=2)
    ap.add_argument("--children", type=int, default=3)
    ap.add_argument("--tournament", type=int, default=3)
    ap.add_argument("--stagnation", type=int, default=3)
    ap.add_argument("--min-fidelity", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--role", default="primary")
    ap.add_argument("--model", default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--init-rounds", type=int, default=None, help="스모크 테스트용 (프로토콜에서는 쓰지 않는다)")
    ap.add_argument("--task-bandit", action="store_true", help="G1: 작업 선택 밴딧")
    ap.add_argument("--replan", action="store_true", help="G2: 실패 원인 기반 재계획 (--task-bandit 필요)")
    ap.add_argument("--budget-alloc", action="store_true", help="G3: 탐색 예산 배분·계통 종료 (--replan 필요)")
    ap.add_argument("--staged-k", action="store_true", help="H1: 단계별 K")
    ap.add_argument("--proposal-div", action="store_true", help="H2: 제안 단계 다양성")
    ap.add_argument("--freeform", action="store_true", help="H3: 자유 형식 경로")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    cfg, protocol = load_yaml("eval.yaml"), load_yaml("protocol.yaml")
    run_id = args.run_id or f"G_s{args.seed}_{time.strftime('%Y%m%d_%H%M')}"
    out_dir = RUNS_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    g, panels = Grammar(), Panels.load()
    data = EvalData.build(panels)
    ev = Evaluator.from_panels(g, panels, rows=data.rows)
    llm = LLM.from_config(args.role, model=args.model, run_id=run_id)
    cgen = LLMHypothesisGeneratorC(g, llm, templates_per_hypothesis=args.templates_per_hyp,
                                   min_combinations=cfg["min_fill_combinations"], min_fidelity=args.min_fidelity)
    evo = LLMEvolverD(cgen)
    tau, _, _ = control_threshold(protocol["control"]["runs"], args.budget, protocol["control"]["quantile_cap"])
    diag = Diagnoser(tau, protocol["selection"]["min_t"])
    memory = ReflectionMemory(diag.recent)
    trials = TrialLog(run_id, "G")
    if not args.task_bandit:
        raise SystemExit("켤 장치를 하나 이상 지정하라 (--task-bandit)")
    rp = Replanner() if args.replan else None
    if args.budget_alloc and not args.replan:
        raise SystemExit("--budget-alloc은 --replan 위에 쌓는다")
    bcfg = load_yaml("adaptive.yaml")["budget"] if args.budget_alloc else None
    alloc_log: list[dict] = []
    lin_fail: dict[int, int] = {}
    staged = None
    if args.staged_k:
        sk = load_yaml("longrun.yaml")["staged_k"]
        if sk["promote"] != "tau":
            raise ValueError(sk["promote"])
        staged = (int(sk["k0"]), int(sk["k_max"]), float(tau))
    replans: list[dict] = []
    replan_out: list[dict] = []                   # 평가까지 간 재계획 자식 (보상 기록)
    bandit = TaskBandit(np.random.default_rng(args.seed + 7919))   # 밴딧 난수는 채우기 난수와 분리
    lineage_best: dict[int, list[float]] = {}
    rng = np.random.default_rng(args.seed)
    rng_ff = np.random.default_rng(args.seed + 15485863)          # H3 섭동 난수 (채우기 난수와 분리)
    dm = DiversityManager(g, rng)
    targeter, pd_cfg, pd_log = None, None, []
    if args.proposal_div:
        pd_cfg = load_yaml("longrun.yaml")["proposal_diversity"]
        targeter = ProposalTargeter(g, cgen.categories, np.random.default_rng(args.seed + 104729))
    ffgen, ff_cfg, diag_ff, ff_log = None, None, None, []
    if args.freeform:
        ff_cfg = load_yaml("longrun.yaml")["freeform"]
        ffgen = FreeformGenerator(cgen, ff_cfg["n_perturb"], ff_cfg["min_variants"])
        tau_ff, _, _ = control_threshold(protocol["control"]["freeform_runs"], args.budget,
                                         protocol["control"]["quantile_cap"])
        diag_ff = Diagnoser(tau_ff, protocol["selection"]["min_t"])
    ff_trials = 0
    init_queue = [c for c in cgen.categories if c != "other"]
    rng.shuffle(init_queue)
    if args.init_rounds is not None:
        init_queue = init_queue[: args.init_rounds * args.hyp_per_round]

    pool: list[dict] = []
    c_history: list[dict] = []
    seen: set[str] = set()
    hyp_file = (out_dir / "hypotheses.jsonl").open("a", encoding="utf-8")
    div_file = (out_dir / "diversity.jsonl").open("a", encoding="utf-8")

    def evaluate(h, t, fidelity, op, parents, round_, rationale=""):
        try:
            r = evaluate_template(t, g, ev, data, cfg, rng, trials, max_fills=args.budget - trials.n, sign=h.sign,
                                  details=True, staged=staged, round=round_, model=llm.model, hypothesis=hypothesis_record(h),
                                  fidelity=fidelity, op=op, parents=parents)
        except ExprError as e:
            log.warning("템플릿 평가 실패, 건너뛴다: %s (%s)", t.text, e)
            return None
        if not r.get("n_fills"):
            return None
        ind = {**r, "id": len(pool), "round": round_, "op": op, "parents": parents, "hypothesis": h, "template": t,
               "slots_text": slots_to_text({k: s.spec for k, s in t.slots.items()}), "fidelity": fidelity,
               "rationale": rationale}
        ind["lineage"] = pool[parents[0]]["lineage"] if parents else ind["id"]
        if parents:                                       # G3: 마지막 개선 이후 계통 최고를 못 넘은 연속 자식 수
            lb = max(fit(p) for p in pool if p["lineage"] == ind["lineage"])
            lin_fail[ind["lineage"]] = 0 if fit(ind) > lb else lin_fail.get(ind["lineage"], 0) + 1
        ind["max_corr"], ind["similar"] = most_similar(r["reb_ranks"], pool)
        ind["failure"] = diag.classify(r, ind["max_corr"])
        pool.append(ind)
        if targeter is not None:
            targeter.observe(h)
        memory.add(ind)
        ind["dedupe"] = dm.add(ind)
        c_history.append({"hypothesis_id": h.id, "hypothesis_brief": h.brief(), "score": r["score"]})
        hyp_file.write(json.dumps({**hypothesis_record(h), "individual": ind["id"], "op": op, "parents": parents},
                                  ensure_ascii=False) + "\n")
        return ind

    def evaluate_ff(h, t, round_):
        """H3: 자유 형식 완성 수식 (원래 + 윈도우 섭동, 중앙값). 부호는 적용하지 않는다."""
        nonlocal ff_trials
        n0 = trials.n
        try:
            r = evaluate_expr(t.expr, g, ev, data, cfg, rng_ff, trials, max_fills=args.budget - trials.n,
                              n_perturb=ff_cfg["n_perturb"], min_variants=ff_cfg["min_variants"], details=True,
                              round=round_, model=llm.model, hypothesis={**hypothesis_record(h), "post_hoc": True},
                              fidelity=None, op="freeform", parents=[])
        except ExprError as e:
            log.warning("자유 형식 평가 실패, 건너뛴다: %s (%s)", t.text, e)
            return None
        ff_trials += trials.n - n0
        if not r.get("n_fills"):
            return None
        ind = {**r, "id": len(pool), "round": round_, "op": "freeform", "parents": [], "hypothesis": h, "template": t,
               "slots_text": "(완성 수식, 윈도우 섭동 평가)", "fidelity": None, "rationale": h.statement, "path": "freeform"}
        ind["lineage"] = ind["id"]
        dm.no_parent.add(ind["lineage"])
        ind["max_corr"], ind["similar"] = most_similar(r["reb_ranks"], pool)
        ind["failure"] = diag_ff.classify(r, ind["max_corr"])
        pool.append(ind)
        memory.add(ind)
        ind["dedupe"] = dm.add(ind)
        ff_log.append({"round": round_, "id": ind["id"], "expr": t.text, "score": r["score"],
                       "t": r.get("t_median"), "failure": ind["failure"], "active": ind["active"]})
        hyp_file.write(json.dumps({**hypothesis_record(h), "post_hoc": True, "individual": ind["id"], "op": "freeform",
                                   "parents": []}, ensure_ascii=False) + "\n")
        return ind

    def fit(p):
        return p["score"] if p["score"] == p["score"] else -np.inf

    def inject(round_, seed, category):
        if targeter is None:
            hyps = cgen.propose(1, c_history, round_, [category] if category else None, seed)
            pairs = cgen.translate(hyps, seen, seed)[:1] if hyps else []
        else:                                             # H2: 목표를 주고 따르는지 검사한다
            cat, pair = targeter.target(dm.active, category)
            d = targeter.directive(cat, pair)
            hyps, tries = [], 0
            for r in range(pd_cfg["retries"] + 1):
                tries += 1
                extra = "" if r == 0 else "\n이전 제안이 목표(카테고리·두 정보 유형)를 따르지 않았다. 반드시 따르라."
                hyps = [h for h in cgen.propose(1, c_history, round_, [cat], seed + 997 * r, d + extra)
                        if targeter.hyp_ok(h, cat, pair)]
                if hyps:
                    break
            pairs = cgen.translate(hyps, seen, seed, targeter.template_check(pair))[:1] if hyps else []
            pd_log.append({"round": round_, "category": cat, "pair": list(pair) if pair else None,
                           "hyp_ok": bool(hyps), "tries": tries, "translated": bool(pairs)})
        forb = dm.forbidden()
        ok = []
        for h, t in pairs:
            try:
                dm.check_forbidden(t.expr, forb)
                ok.append((h, t))
            except ExprError:
                pass
        return [(p.hypothesis, p.template, p.fidelity, "inject", []) for p in cgen.fidelity(ok, seed)]

    t_start, round_, best_hist = time.time(), 0, []
    while trials.n < args.budget:
        round_ += 1
        seed = args.seed * 1000 + round_
        if init_queue or not dm.active:                   # 1. 초기화 (C·D와 같음)
            forced = [init_queue.pop(0) for _ in range(min(args.hyp_per_round, len(init_queue)))] or None
            _, pairs = cgen.round(args.hyp_per_round, c_history, seen, round_, forced, seed=seed)
            for p in pairs:
                if trials.n >= args.budget:
                    break
                evaluate(p.hypothesis, p.template, p.fidelity, "init", [], round_)
            kind = "초기화"
        else:                                             # 2. 진화 (G1: 행동을 밴딧이 고른다)
            over_cat = dm.category_to_inject(list(cgen.categories))
            forb = dm.forbidden()
            check = lambda e: dm.check_forbidden(e, forb)
            children = []                                 # (자식, 맥락, 행동, 보상 기준, 재계획한 부모 실패 유형)
            act_median = float(np.median([fit(p) for p in dm.active if np.isfinite(fit(p))] or [np.nan]))
            def fail(ctx, a, pf):                         # 유효한 자식을 못 만들면 실패
                bandit.update(ctx, a, False)
                if pf is not None:
                    replan_out.append({"failure": pf, "action": a, "success": False, "valid": False})

            open_lin = {p["lineage"] for p in dm.active} - dm.terminated - dm.no_parent
            n_explore = 0
            if bcfg is not None:                          # G3: 활용·탐색 자리 나누기
                g_stag = len(best_hist) > args.stagnation and best_hist[-1] <= best_hist[-1 - args.stagnation]
                share = bcfg["explore_share_stagnant"] if g_stag else bcfg["explore_share"]
                n_explore = args.children if not open_lin else int(round(args.children * share))
                cat_cnt = Counter(p["hypothesis"].category for p in dm.active)
                alloc_log.append({"round": round_, "stagnant": bool(g_stag), "explore": n_explore,
                                  "open_lineages": len(open_lin), "terminated": len(dm.terminated)})
            ff_slot = None
            if ffgen is not None:                         # H3: 자유 형식 자리 (예산 비율·풀 비율 상한)
                n_ff_act = sum(1 for p in dm.active if p.get("path") == "freeform")
                if ff_trials < ff_cfg["budget_share"] * trials.n and n_ff_act < ff_cfg["pool_share_max"] * len(dm.active):
                    ff_slot = args.children - 1
            for i in range(args.children):
                if i == ff_slot:
                    made = ffgen.generate(dm.active, memory.text(), round_, seed + 53 * i, forb, check)
                    if made is not None:
                        children.append(({"ff": made}, None, "freeform", act_median, None))
                    continue
                if i == 0 and over_cat:                   # E의 카테고리 규칙은 그대로
                    children += [(c, None, "inject_category", act_median, None) for c in inject(round_, seed, over_cat)]
                    if bcfg is not None:
                        cat_cnt[over_cat] += 1
                    continue
                if i < n_explore:                         # G3 탐색 자리: 새 가설 계통 (카테고리 쿼터)
                    cat = None
                    if bcfg["category_quota"]:
                        cands = [c for c in cgen.categories if c != "other"]
                        cat = min(cands, key=lambda c: (cat_cnt.get(c, 0), cands.index(c)))
                        cat_cnt[cat] += 1
                    children += [(c, None, "explore", act_median, None) for c in inject(round_, seed + 31 * i, cat)]
                    continue
                L = dm.pick_lineage()
                ctx = lineage_context(lineage_best, L, bandit.window)
                multi = len(open_lin if bcfg is not None else {p["lineage"] for p in dm.active} - dm.no_parent) >= 2
                if bcfg is not None:                      # G3 활용 자리: 새 가설은 탐색 자리가 맡는다
                    a = bandit.choose(ctx, ("mutate", "crossover") if multi else ("mutate",))
                else:
                    a = bandit.choose(ctx, ("mutate", "crossover", "inject") if multi else ("mutate", "inject"))
                p, pf = None, None
                rule = (None, None, "")
                if a == "mutate" and rp is not None:      # G2: 부모의 실패 유형으로 행동을 다시 정한다
                    p = dm.pick_parent(args.tournament, lineage=L)
                    pf = p["failure"]
                    a = rp.action(p["failure"], multi)
                    rule = (rp.mutation_rule(p["failure"], *((p, cfg["min_fill_combinations"]) if bcfg else ()))
                            if a == "mutate" else rule)
                    replans.append({"round": round_, "failure": p["failure"], "action": a,
                                    "target": list(rule[0]) if rule[0] else None})
                if a == "inject":
                    new = inject(round_, seed + 31 * i, None)
                    children += [(c, ctx, a, act_median, pf) for c in new]
                    if not new:
                        fail(ctx, a, pf)
                elif a == "crossover":
                    p1 = p or dm.pick_parent(args.tournament, lineage=L)
                    p2 = dm.pick_parent(args.tournament, exclude_lineage=L)
                    child = evo.crossover(p1, p2, memory.text(), round_, seen, seed + 17 * i, forb, check) if p2 else None
                    if child:
                        children.append((child, ctx, a, max(fit(p1), fit(p2)), pf))
                    else:
                        fail(ctx, a, pf)      # 유효한 자식을 못 만들면 실패
                else:
                    p = p or dm.pick_parent(args.tournament, lineage=L)
                    child = evo.mutate(p, memory.text(), round_, seen, seed + 17 * i, forb, check, *rule)
                    if child:
                        children.append((child, ctx, a, fit(p), pf))
                    else:
                        fail(ctx, a, pf)
            evo_children = [c for c, *_ in children if not isinstance(c, (tuple, dict))]
            scored = cgen.fidelity([(c.hypothesis, c.template) for c in evo_children], seed)
            keep = {id(p.template): p for p in scored}
            for c, ctx, a, ref, pf in children:
                if trials.n >= args.budget:
                    break
                if isinstance(c, dict):
                    ind = evaluate_ff(*c["ff"], round_)
                elif isinstance(c, tuple):
                    ind = evaluate(*c, round_)
                elif id(c.template) in keep:
                    ind = evaluate(c.hypothesis, c.template, keep[id(c.template)].fidelity, c.op, c.parents, round_,
                                   c.rationale)
                else:
                    ind = None                            # 정합성 미달
                if ctx is not None:
                    ok = ind is not None and reward(ind["score"], ref)
                    bandit.update(ctx, a, ok)
                    if ind is not None:
                        ind["bandit"] = {"ctx": ctx, "action": a, "ref": ref, "parent_failure": pf}
                    if pf is not None:
                        replan_out.append({"failure": pf, "action": a, "success": ok, "valid": ind is not None})
                elif ind is not None:
                    ind["slot"] = a                       # 밴딧 밖 자리: inject_category | explore (G3)
            stagnant = False
            kind = "진화" + (f" (카테고리 초과 → {over_cat})" if over_cat else "")
        best = max((fit(p) for p in pool), default=-np.inf)
        best_hist.append(best)
        for L in {p["lineage"] for p in pool}:            # 계통별 최고 점수 기록 (맥락 판정용)
            lineage_best.setdefault(L, []).append(max(fit(p) for p in pool if p["lineage"] == L))
        if bcfg is not None:                              # G3: 계통 종료
            pat = bcfg["terminate"]["patience_children"]
            for L, n in lin_fail.items():
                lb = max(fit(p) for p in pool if p["lineage"] == L)
                if L not in dm.terminated and n >= pat and (not bcfg["terminate"]["below_threshold"] or lb < tau):
                    dm.terminated.add(L)
        dmet = dm.metrics()
        div_file.write(json.dumps({"round": round_, "trials": trials.n, "forbidden": dm.forbidden(), **dmet,
                                   "bandit": bandit.posterior_means()},
                                  ensure_ascii=False) + "\n")
        div_file.flush()
        log.info("라운드 %d %s: 개체 %d (활성 %d, 계통 %d, 엔트로피 %.2f, AST 거리 %s), 시행 %d/%d, 최고 %.3f, LLM $%.4f",
                 round_, kind, len(pool), dmet["active"], dmet["lineages"], dmet["lineage_entropy"],
                 dmet["mean_ast_distance"], trials.n, args.budget, best, llm.totals["cost"])
        pd.DataFrame([{k: v for k, v in p.items() if k not in DROP} | {
            "template": p["template"].text, "category": p["hypothesis"].category,
            "hypothesis_brief": p["hypothesis"].brief(), "similar_id": p["similar"]["id"] if p["similar"] else None,
            "fills": json.dumps(p.get("fills"), ensure_ascii=False, default=str),
            "yearly": json.dumps(p.get("yearly")), "dedupe": json.dumps(p.get("dedupe")),
            "bandit": json.dumps(p.get("bandit"))} for p in pool]
        ).to_parquet(out_dir / "templates.parquet", index=False)
        if round_ > 200:
            raise RuntimeError("라운드가 너무 많다 (LLM이 유효한 자식을 거의 만들지 못한다)")
    hyp_file.close()
    div_file.close()

    s = cgen.stats
    summary = {"run_id": run_id, "method": "G", "devices": {"task_bandit": args.task_bandit, "replan": args.replan,
                                                            "budget_alloc": args.budget_alloc, "staged_k": args.staged_k,
                                                            "proposal_div": args.proposal_div, "freeform": args.freeform},
               "proposal_div": {"requests": len(pd_log), "hyp_ok": sum(r["hyp_ok"] for r in pd_log),
                                "translated": sum(r["translated"] for r in pd_log),
                                "retried": sum(r["tries"] > 1 for r in pd_log),
                                "pairs_used": len(targeter.used), "pairs_total": len(g.info_types) * (len(g.info_types) - 1) // 2,
                                "log": pd_log} if targeter else None,
               "freeform": {"slots": ffgen.stats["requested"], "valid": ffgen.stats["valid_first"] + ffgen.stats["valid_after_repair"],
                            "repaired": ffgen.stats["valid_after_repair"], "invalid": ffgen.stats["invalid"],
                            "trials": ff_trials, "threshold": diag_ff.threshold,
                            "pass_score": sum(1 for r in ff_log if r["score"] == r["score"] and r["score"] >= diag_ff.threshold),
                            "pass": sum(1 for r in ff_log if r["failure"] == "pass"),
                            "active_end": sum(1 for p in dm.active if p.get("path") == "freeform"),
                            "log": ff_log, "errors": ffgen.stats["errors"][:10]} if ffgen else None,
               "staged_k": {"promoted": sum(1 for p in pool if p.get("promoted")),
                            "not_promoted": sum(1 for p in pool if p.get("promoted") is False)} if staged else None,
               "budget_alloc": {"rounds": alloc_log, "terminated": sorted(dm.terminated),
                                "explore_children": sum(1 for p in pool if p.get("slot") == "explore")}
               if bcfg is not None else None,
               "replan": {"requests": len(replans),
                          "by_failure": {f"{f}->{a}": n for (f, a), n in
                                         Counter((r["failure"], r["action"]) for r in replans).items()},
                          "success_rate": {f"{f}->{a}": round(float(np.mean([r["success"] for r in replan_out
                                                                          if (r["failure"], r["action"]) == (f, a)])), 3)
                                           for f, a in {(r["failure"], r["action"]) for r in replan_out}},
                          "evaluated": len(replan_out)},
               "bandit": {"posterior": bandit.posterior_means(),
                          "choices": {f"{c}/{a}": n for (c, a), n in
                                      Counter((h["ctx"], h["action"]) for h in bandit.history).items()},
                          "success_rate": {f"{c}/{a}": round(float(np.mean([h["success"] for h in bandit.history
                                                                            if h["ctx"] == c and h["action"] == a])), 3)
                                           for c, a in {(h["ctx"], h["action"]) for h in bandit.history}}}, "model": llm.model, "seed": args.seed, "budget": args.budget,
               "trials": trials.n, "individuals": len(pool), "rounds": round_, "threshold": tau,
               "diversity_version": dm.version, "diversity": dm.metrics(),
               "ops": dict(Counter(p["op"] for p in pool)), "failures": dict(Counter(p["failure"] for p in pool)),
               "category_counts": dict(Counter(p["hypothesis"].category for p in pool)),
               "seconds_total": round(time.time() - t_start, 1),
               "llm": {k: round(v, 6) if isinstance(v, float) else v for k, v in llm.totals.items()},
               "gen_init": {"hyp_valid": s.hyp_valid, "tmpl_valid_first": s.tmpl_valid_first,
                            "tmpl_valid_after_repair": s.tmpl_valid_after_repair, "tmpl_invalid": s.tmpl_invalid,
                            "fidelity_dropped": s.fidelity_dropped},
               "gen_evo": {k: v for k, v in evo.stats.items() if k != "errors"},
               "error_examples": (s.errors + evo.stats["errors"])[:20],
               "best_score": max((p["score"] for p in pool if p["score"] == p["score"]), default=None)}
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    log.info("완료 → %s\n%s", out_dir, json.dumps({k: summary[k] for k in ("trials", "individuals", "ops", "diversity",
                                                                         "seconds_total", "llm", "best_score")},
                                                   ensure_ascii=False))


if __name__ == "__main__":
    main()
