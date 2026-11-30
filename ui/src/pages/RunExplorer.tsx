import { useQuery } from '@tanstack/react-query'
import { useMemo, useState } from 'react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import { api, fmt, OP_COLORS } from '../api'
import Chart from '../components/Chart'
import LineageGraph from '../components/LineageGraph'
import TemplatePanel from '../components/TemplatePanel'
import { Card, Loading, Page, Stat } from '../components/ui'

export default function RunExplorer() {
  const { runId = '' } = useParams()
  const [sp] = useSearchParams()
  const [sel, setSel] = useState<number | null>(sp.get('t') == null ? null : Number(sp.get('t')))
  const [hideIsolated, setHideIsolated] = useState(false)
  const lin = useQuery({ queryKey: ['lineage', runId], queryFn: () => api.lineage(runId) })
  const tri = useQuery({ queryKey: ['trials', runId], queryFn: () => api.trials(runId) })
  const div = useQuery({ queryKey: ['diversity', runId], queryFn: () => api.diversity(runId) })
  const runs = useQuery({ queryKey: ['runs'], queryFn: api.runs })
  const run = runs.data?.find((r) => r.run_id === runId)

  const nodes = lin.data?.nodes ?? []
  const gate = lin.data?.gate_t ?? 1.65
  const ops = useMemo(() => [...new Set(nodes.map((n) => n.op))], [nodes])
  const bestCurve = useMemo(() => {
    let best = -Infinity
    return [...nodes].sort((a, b) => a.id - b.id).map((n) => {
      best = Math.max(best, n.score ?? -Infinity)
      return [n.id, Number.isFinite(best) ? best : null]
    })
  }, [nodes])
  const rounds = useMemo(() => [...new Set(nodes.map((n) => n.round))].sort((a, b) => a - b), [nodes])

  return (
    <Page title={runId} sub={<><Link to="/runs" className="text-sky-700 hover:underline">← 실행 목록</Link> · <Link to={`/runs/${runId}/llm`} className="text-sky-700 hover:underline">LLM 호출 보기 →</Link></>}>
      <Card className="mb-4">
        <div className="grid grid-cols-7 gap-3">
          <Stat label="방식" value={run?.method ?? '–'} hint={run?.model ?? undefined} />
          <Stat label="템플릿" value={nodes.length} />
          <Stat label="라운드" value={run?.rounds ?? '–'} />
          <Stat label="최고 적합도" value={fmt.num(run?.best_fitness)} tone={(run?.best_fitness ?? 0) >= gate ? 'good' : 'default'} />
          <Stat label="최종 선택" value={run?.n_selected ?? '–'} />
          <Stat label="LLM 호출·비용" value={run?.llm_cost == null ? '–' : `$${run.llm_cost.toFixed(3)}`} hint={run?.llm_calls ? `${run.llm_calls}회` : undefined} />
          <Stat label="시간" value={run?.seconds == null ? '–' : `${Math.round(run.seconds / 60)}분`} />
        </div>
      </Card>

      <div className="grid grid-cols-2 gap-4 mb-4">
        <Card title="진화 과정 · 템플릿 적합도와 최고값">
          <Loading q={lin} />
          {!!nodes.length && (
            <Chart
              onClick={(p) => { const d = p.data as number[] | undefined; if (p.seriesName !== '최고값' && d) setSel(d[0]) }}
              option={{
                legend: { top: 0, type: 'scroll' },
                tooltip: { trigger: 'item', formatter: (p: unknown) => { const q = p as { seriesName: string; data: number[] }; return `${q.seriesName} #${q.data[0]}: ${q.data[1]?.toFixed(2)}` } },
                xAxis: { type: 'value', name: '템플릿 순서', nameLocation: 'middle', nameGap: 22 },
                yAxis: { type: 'value', name: '적합도' },
                series: [
                  ...ops.map((op) => ({
                    name: op, type: 'scatter' as const, symbolSize: 7, itemStyle: { color: OP_COLORS[op] ?? '#64748b' },
                    data: nodes.filter((n) => n.op === op && n.score != null).map((n) => [n.id, n.score as number]),
                  })),
                  { name: '최고값', type: 'line' as const, step: 'end' as const, data: bestCurve, showSymbol: false, lineStyle: { color: '#0f172a' },
                    markLine: { silent: true, symbol: 'none', data: [{ yAxis: gate, name: '관문' }], lineStyle: { type: 'dashed', color: '#10b981' }, label: { formatter: `관문 ${gate}` } } },
                ],
              }}
            />
          )}
        </Card>
        <Card title="t (원 신호) vs t (알려진 팩터 제거) · 둘 다 관문 이상이면 통과">
          {!!nodes.length && (
            <Chart
              onClick={(p) => { const d = p.data as number[] | undefined; if (d) setSel(d[2]) }}
              option={{
                tooltip: { trigger: 'item', formatter: (p: unknown) => { const d = (p as { data: number[] }).data; return `#${d[2]} t ${d[0]?.toFixed(2)} / 제거 후 ${d[1]?.toFixed(2)}` } },
                xAxis: { type: 'value', name: 't 원 신호', nameLocation: 'middle', nameGap: 22 },
                yAxis: { type: 'value', name: 't 제거 후' },
                series: [{
                  type: 'scatter', symbolSize: 8,
                  data: nodes.filter((n) => n.t_raw != null && n.t_resid != null).map((n) => ({
                    value: [n.t_raw as number, n.t_resid as number, n.id],
                    itemStyle: { color: n.selection === 'selected' ? '#10b981' : n.selection ? '#f59e0b' : '#94a3b8' },
                  })),
                  markLine: { silent: true, symbol: 'none', lineStyle: { type: 'dashed', color: '#10b981' }, data: [{ xAxis: gate }, { yAxis: gate }] },
                }],
              }}
            />
          )}
        </Card>
      </div>

      <div className="grid grid-cols-3 gap-4 mb-4">
        <Card title="계보 트리 (테두리 색 = 연산, 초록 = 최종 선택, 주황 = 선택 단계 탈락)" className="col-span-2"
          right={<label className="text-xs flex items-center gap-1"><input type="checkbox" checked={hideIsolated} onChange={(e) => setHideIsolated(e.target.checked)} />자식 없는 초기 템플릿 숨기기</label>}>
          <div className="flex gap-3 text-xs mb-2">
            {Object.entries(OP_COLORS).filter(([k]) => ops.includes(k)).map(([k, c]) => (
              <span key={k} className="flex items-center gap-1"><span className="w-3 h-3 rounded-sm inline-block" style={{ background: c }} />{k}</span>
            ))}
          </div>
          {lin.data && <LineageGraph data={lin.data} selectedId={sel} onSelect={setSel} hideIsolated={hideIsolated} />}
        </Card>
        <Card title="템플릿 상세">
          <div className="max-h-[600px] overflow-auto">
            <TemplatePanel runId={runId} tid={sel} onSelect={setSel} />
          </div>
        </Card>
      </div>

      <div className="grid grid-cols-2 gap-4">
        <Card title="라운드별 연산 구성">
          {!!nodes.length && (
            <Chart height={220} option={{
              legend: { top: 0 }, tooltip: { trigger: 'axis' },
              xAxis: { type: 'category', data: rounds.map((r) => `R${r}`) }, yAxis: { type: 'value' },
              series: ops.map((op) => ({ name: op, type: 'bar' as const, stack: 'ops', itemStyle: { color: OP_COLORS[op] },
                data: rounds.map((r) => nodes.filter((n) => n.round === r && n.op === op).length) })),
            }} />
          )}
        </Card>
        <Card title="라운드별 다양성 · 채우기 점수">
          <Loading q={div} />
          {!!div.data?.length && (
            <Chart height={220} option={{
              legend: { top: 0 }, tooltip: { trigger: 'axis' },
              xAxis: { type: 'category', data: div.data.map((d) => `R${d.round}`) },
              yAxis: [{ type: 'value', name: '엔트로피' }, { type: 'value', name: 'AST 거리', max: 1 }],
              series: [
                { name: '계통 엔트로피', type: 'line', data: div.data.map((d) => d.lineage_entropy) },
                { name: '평균 AST 거리', type: 'line', yAxisIndex: 1, data: div.data.map((d) => d.mean_ast_distance) },
              ],
            }} />
          )}
          <div className="text-xs text-slate-400 mt-1">시행 {tri.data?.length ?? '–'}회 · 채우기 점수 최고 {fmt.num(tri.data?.at(-1)?.best)}</div>
        </Card>
      </div>
    </Page>
  )
}
