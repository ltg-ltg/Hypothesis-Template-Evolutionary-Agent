import { useQuery } from '@tanstack/react-query'
import { Link } from 'react-router-dom'
import { api, fmt, OP_COLORS, SELECTION_LABEL } from '../api'
import Chart from './Chart'
import { Badge, Empty, Loading, Stat } from './ui'

export default function TemplatePanel({ runId, tid, onSelect }: { runId: string; tid: number | null; onSelect: (id: number) => void }) {
  const q = useQuery({ queryKey: ['template', runId, tid], queryFn: () => api.template(runId, tid!), enabled: tid != null })
  if (tid == null) return <Empty>계보 노드나 산점도 점을 누르면 템플릿 상세가 보인다.</Empty>
  if (!q.data) return <Loading q={q} />
  const d = q.data
  const yearly = Object.entries(d.yearly ?? {})
  return (
    <div className="space-y-4 text-sm">
      <div>
        <div className="flex items-center gap-2 mb-1">
          <span className="font-semibold">#{d.id}</span>
          <span className="text-xs px-1.5 rounded text-white" style={{ background: OP_COLORS[d.op] ?? '#64748b' }}>{d.op}</span>
          <span className="text-xs text-slate-500">라운드 {d.round}</span>
          {d.selection && <Badge kind={d.selection}>{SELECTION_LABEL[d.selection] ?? d.selection}</Badge>}
        </div>
        <div className="font-mono text-xs bg-slate-50 border border-slate-200 rounded p-2 break-all">{d.template}</div>
        {d.llm_call != null && (
          <div className="text-xs mt-1">
            <Link className="text-sky-700 hover:underline" to={`/runs/${runId}/llm?call=${d.llm_call}`}>이 수식이 처음 나온 LLM 응답 #{d.llm_call} (추정) →</Link>
          </div>
        )}
        {!!d.parents?.length && (
          <div className="text-xs text-slate-500 mt-1">
            부모: {d.parents.map((p) => <button key={p} className="text-sky-700 hover:underline mr-1" onClick={() => onSelect(p)}>#{p}</button>)}
          </div>
        )}
      </div>
      <div className="grid grid-cols-3 gap-2">
        <Stat label="적합도" value={fmt.num(d.score)} />
        <Stat label="t (원 신호)" value={fmt.num(d.t_raw)} />
        <Stat label="t (팩터 제거)" value={fmt.num(d.t_resid)} />
      </div>
      {d.slots_text && (
        <div>
          <div className="text-xs text-slate-500 mb-1">슬롯</div>
          <pre className="text-xs whitespace-pre-wrap bg-slate-50 rounded p-2">{d.slots_text}</pre>
        </div>
      )}
      {d.rationale && (
        <div>
          <div className="text-xs text-slate-500 mb-1">LLM 근거</div>
          <div className="text-xs whitespace-pre-wrap">{d.rationale}</div>
        </div>
      )}
      {d.failure && <div className="text-xs text-rose-600">진단: {String(d.failure)}</div>}
      {!!d.fills?.length && (
        <div>
          <div className="text-xs text-slate-500 mb-1">채우기 ({d.fills.length})</div>
          <table className="w-full text-xs">
            <thead className="text-slate-500 text-left"><tr><th>채우기</th><th className="text-right">점수</th><th className="text-right">IR 학습</th><th className="text-right">IR 검증</th></tr></thead>
            <tbody>
              {d.fills.map((f, i) => (
                <tr key={i} className="border-t border-slate-100">
                  <td className="font-mono py-0.5">{Object.entries(f.fill).map(([k, v]) => `${k}=${v}`).join(', ')}</td>
                  <td className="text-right tabular-nums">{fmt.num(f.score)}</td>
                  <td className="text-right tabular-nums">{fmt.num(f.ir_net_train)}</td>
                  <td className="text-right tabular-nums">{fmt.num(f.ir_net_valid)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {!!yearly.length && (
        <div>
          <div className="text-xs text-slate-500">연도별 순초과 (기준 채우기)</div>
          <Chart height={160} option={{
            grid: { left: 40, right: 8, top: 10, bottom: 24 },
            xAxis: { type: 'category', data: yearly.map(([y]) => y) },
            yAxis: { type: 'value', axisLabel: { formatter: (v: number) => `${(v * 100).toFixed(0)}%` } },
            tooltip: { trigger: 'axis', valueFormatter: (v) => `${((v as number) * 100).toFixed(2)}%` },
            series: [{ type: 'bar', data: yearly.map(([, v]) => ({ value: v, itemStyle: { color: v >= 0 ? '#10b981' : '#f43f5e' } })) }],
          }} />
        </div>
      )}
    </div>
  )
}
