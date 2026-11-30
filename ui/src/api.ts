// API 클라이언트와 응답 타입 (hte/api/app.py, readers.py와 맞춘다)
export type Track = 'A' | 'B'

export interface TaskStatus {
  name: string
  state: string
  wake?: boolean
  last: string | null
  next: string | null
  result: number | null
  result_text: string | null
}

export interface PerfSummary {
  records?: number
  by_status?: Record<string, number>
  valid_realized_weeks?: number
  excess_net_annual?: number
  ir_net?: number | null
  ir_net_t?: number | null
  cumulative_excess_net?: number
  mean_turnover?: number
  mean_bought?: number
  verdict?: string
}

export interface WeeklyPerf {
  signal_date: string
  status: string
  realized: boolean
  entry_date?: string
  exit_date?: string
  n_holdings?: number
  n_bought?: number
  turnover?: number
  cost?: number
  port?: number
  bench?: number
  excess_gross?: number
  excess_net?: number
}

export interface RecordRow {
  signal_date: string
  entry_date?: string
  deadline?: string
  status: string
  n_universe?: number
  n_valid_signal?: number
  n_holdings?: number
  n_candidates: number
  written_at?: string
  reason?: string
}

export interface Holding {
  ticker: string
  name: string | null
  weight: number
  signal: number
}

export interface ForwardRecord extends RecordRow {
  track?: Track
  holdings?: Holding[]
  candidates?: string[][]
}

export interface LogTail {
  file: string | null
  lines: string[]
}

export interface Status {
  tasks: TaskStatus[]
  panel: { end: string | null; built_at: string | null; shape: number[] | null }
  performance: Record<Track, PerfSummary>
  latest_records: Record<Track, RecordRow | null>
  logs: Record<'weekly' | 'daily' | 'discover', LogTail>
}

export interface RunRow {
  run_id: string
  method: string | null
  model: string | null
  seed: number | null
  budget: number | null
  rounds: number | null
  best_fitness: number | null
  seconds: number | null
  llm_cost: number | null
  llm_calls: number | null
  n_selected: number | null
  has_lineage: boolean
}

export interface LineageNode {
  id: number
  round: number
  op: string
  template: string
  score: number | null
  t_raw: number | null
  t_resid: number | null
  flipped: boolean
  active: boolean | null
  lineage: number | null
  selection: string | null
}

export interface Lineage {
  run_id: string
  gate_t: number | null
  nodes: LineageNode[]
  edges: { source: number; target: number }[]
}

export interface TrialRow {
  trial: number
  round: number | null
  op: string | null
  score: number | null
  best: number | null
  fill_kind: string | null
}

export interface DiversityRow {
  round: number
  trials: number
  lineage_entropy: number
  mean_ast_distance: number
  active?: number
  lineages?: number
}

export interface Fill {
  fill: Record<string, string | number>
  score: number | null
  ir_net_train?: number | null
  ir_net_valid?: number | null
  turnover?: number | null
}

export type TemplateDetail = Record<string, unknown> & {
  id: number
  template: string
  op: string
  round: number
  parents: number[]
  score: number | null
  t_raw: number | null
  t_resid: number | null
  slots_text?: string
  fitness_text?: string
  rationale?: string
  failure?: string | null
  fills?: Fill[]
  yearly?: Record<string, number>
  selection: string | null
  llm_call?: number | null
}

async function get<T>(path: string): Promise<T> {
  const r = await fetch(path)
  if (!r.ok) throw new Error(`${r.status} ${path}`)
  return r.json() as Promise<T>
}

export const api = {
  status: () => get<Status>('/api/status'),
  records: (t: Track) => get<RecordRow[]>(`/api/forward/${t}/records`),
  record: (t: Track, d: string) => get<ForwardRecord>(`/api/forward/${t}/records/${d}`),
  performance: (t: Track) => get<{ summary: PerfSummary; weekly: WeeklyPerf[] }>(`/api/forward/${t}/performance`),
  runs: () => get<RunRow[]>('/api/runs'),
  lineage: (id: string) => get<Lineage>(`/api/runs/${id}/lineage`),
  trials: (id: string) => get<TrialRow[]>(`/api/runs/${id}/trials`),
  diversity: (id: string) => get<DiversityRow[]>(`/api/runs/${id}/diversity`),
  template: (id: string, tid: number) => get<TemplateDetail>(`/api/runs/${id}/templates/${tid}`),
}

// 표시용
export const fmt = {
  num: (v: number | null | undefined, d = 2) => (v == null || Number.isNaN(v) ? '–' : v.toFixed(d)),
  pct: (v: number | null | undefined, d = 2) => (v == null || Number.isNaN(v) ? '–' : `${(v * 100).toFixed(d)}%`),
  dt: (s: string | null | undefined) => (s ? s.replace('T', ' ').slice(0, 16) : '–'),
}

export const OP_COLORS: Record<string, string> = {
  init: '#64748b',
  mutate: '#2563eb',
  crossover: '#9333ea',
  inject: '#ea580c',
  local: '#0d9488',
  smooth: '#ca8a04',
}

export const SELECTION_LABEL: Record<string, string> = {
  selected: '선택',
  dup_corr: '중복(상관)',
  fail_t: 't 관문 탈락',
  fail_novelty: '새로움 탈락',
  fail_sign: '부호 탈락',
  fail_coverage: '커버리지 탈락',
  pass_not_top_k: '상위 k 밖',
}

// ---------------------------------------------------------------- 2차
export interface PoolMember {
  key: string
  run_id: string
  candidate_id: string
  score: number
  sign: number
  template: string | null
  adopted_exprs: string[]
  batch: string
  admitted_at: string
  max_corr_pool?: number | null
  retired_at?: string
  retire_batch?: string
}

export interface Pool {
  version: number
  updated_at: string
  batch: string
  members: PoolMember[]
  retired: PoolMember[]
  history: { event: string; batch: string; at: string; key: string }[]
}

export interface BatchRow {
  batch: string
  kind: 'real' | 'rehearsal' | 'incomplete'
  as_of: string | null
  runs: number
  runs_failed: number
  n_selected: number
  admitted: number
  rejected: number
  retired: number
  pool_after: number | null
  llm_cost_usd: number | null
  finished_at: string | null
}

export interface BatchDetail {
  batch: string
  kind: BatchRow['kind']
  summary: Record<string, unknown> & {
    window?: { warmup_start: string; segments: Record<string, { start: string; end: string | null }> }
    admitted?: string[]
    rejected?: { key: string; dup_of: string; dup_of_status?: string; corr: number }[]
    retired?: string[]
  }
  funnel: Record<string, number>
  runs: { run_id: string; trials: number; candidates: number; pass_score: number; selected: number; threshold: number; statuses: Record<string, number>; llm_cost: number | null; seconds: number | null }[]
  candidates: { run_id: string; candidate_id: string; template: string; score: number; t_combined: number | null; resid_t: number | null; status: string }[]
}

export interface LlmCallRow {
  idx: number
  at: string
  tag: string
  model: string
  provider: string | null
  temperature: number | null
  prompt_tokens: number | null
  completion_tokens: number | null
  reasoning_tokens: number | null
  cost: number | null
  seconds: number | null
  finish_reason: string | null
  templates: number[]
}

export interface LlmCall extends LlmCallRow {
  messages: { role: string; content: string }[]
  response: string
}

export const api2 = {
  pool: () => get<Pool>('/api/pool'),
  batches: () => get<BatchRow[]>('/api/discovery/batches'),
  batch: (b: string) => get<BatchDetail>(`/api/discovery/batches/${b}`),
  llmCalls: (run: string) => get<LlmCallRow[]>(`/api/runs/${run}/llm`),
  llmCall: (run: string, i: number) => get<LlmCall>(`/api/runs/${run}/llm/${i}`),
}
