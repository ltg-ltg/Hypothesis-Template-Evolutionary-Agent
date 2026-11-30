import { useQuery } from '@tanstack/react-query'
import { useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { api, fmt } from '../api'
import { Card, Loading, Page } from '../components/ui'

export default function Runs() {
  const q = useQuery({ queryKey: ['runs'], queryFn: api.runs })
  const [text, setText] = useState('V2B_d')
  const [onlyLineage, setOnlyLineage] = useState(true)
  const rows = useMemo(
    () => (q.data ?? []).filter((r) => (!onlyLineage || r.has_lineage) && r.run_id.toLowerCase().includes(text.toLowerCase())),
    [q.data, text, onlyLineage],
  )
  return (
    <Page title="실행 탐색" sub="탐색 실행 하나를 골라 진화 과정과 계보를 본다.">
      <Card>
        <div className="flex gap-3 mb-3 items-center">
          <input value={text} onChange={(e) => setText(e.target.value)} placeholder="실행 id 검색 (예: V2B_d, D2026)" className="border border-slate-300 rounded px-2 py-1 text-sm w-72" />
          <label className="text-sm flex items-center gap-1">
            <input type="checkbox" checked={onlyLineage} onChange={(e) => setOnlyLineage(e.target.checked)} /> 계보 기록이 있는 실행만
          </label>
          <span className="text-xs text-slate-500 ml-auto">{rows.length}개</span>
        </div>
        <Loading q={q} />
        <table className="w-full text-sm">
          <thead className="text-xs text-slate-500 text-left">
            <tr>
              <th className="py-1">실행</th><th>방식</th><th>모델</th><th className="text-right">시드</th><th className="text-right">라운드</th>
              <th className="text-right">최고 적합도</th><th className="text-right">선택</th><th className="text-right">LLM 비용</th><th className="text-right">시간</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.run_id} className="border-t border-slate-100 hover:bg-slate-50">
                <td className="py-1.5">{r.has_lineage ? <Link className="text-sky-700 hover:underline" to={`/runs/${r.run_id}`}>{r.run_id}</Link> : r.run_id}</td>
                <td>{r.method ?? '–'}</td>
                <td className="text-xs text-slate-500">{r.model ?? '–'}</td>
                <td className="text-right tabular-nums">{r.seed ?? '–'}</td>
                <td className="text-right tabular-nums">{r.rounds ?? '–'}</td>
                <td className="text-right tabular-nums">{fmt.num(r.best_fitness)}</td>
                <td className="text-right tabular-nums">{r.n_selected ?? '–'}</td>
                <td className="text-right tabular-nums">{r.llm_cost == null ? '–' : `$${r.llm_cost.toFixed(3)}`}</td>
                <td className="text-right tabular-nums">{r.seconds == null ? '–' : `${Math.round(r.seconds / 60)}분`}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Card>
    </Page>
  )
}
