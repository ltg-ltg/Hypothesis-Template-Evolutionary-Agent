import { useQuery } from '@tanstack/react-query'
import { useState } from 'react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import { api2, fmt } from '../api'
import { Card, Empty, Loading, Page, Stat } from '../components/ui'

function Block({ title, text, open = false }: { title: string; text: string; open?: boolean }) {
  return (
    <details open={open} className="border border-slate-200 rounded mb-2">
      <summary className="px-2 py-1 text-xs text-slate-600 cursor-pointer bg-slate-50">{title} · {text.length.toLocaleString()}자</summary>
      <pre className="text-[11px] leading-4 whitespace-pre-wrap break-words p-2 max-h-[480px] overflow-auto">{text}</pre>
    </details>
  )
}

function pretty(s: string) {
  try {
    return JSON.stringify(JSON.parse(s), null, 2)
  } catch {
    return s
  }
}

export default function LlmCalls() {
  const { runId = '' } = useParams()
  const [sp, setSp] = useSearchParams()
  const idx = sp.get('call') == null ? null : Number(sp.get('call'))
  const [tag, setTag] = useState('')
  const list = useQuery({ queryKey: ['llm', runId], queryFn: () => api2.llmCalls(runId) })
  const one = useQuery({ queryKey: ['llm', runId, idx], queryFn: () => api2.llmCall(runId, idx!), enabled: idx != null })
  const rows = (list.data ?? []).filter((c) => !tag || c.tag === tag)
  const tags = [...new Set((list.data ?? []).map((c) => c.tag))]
  const tot = (list.data ?? []).reduce((a, c) => ({ cost: a.cost + (c.cost ?? 0), sec: a.sec + (c.seconds ?? 0), tok: a.tok + (c.completion_tokens ?? 0) }), { cost: 0, sec: 0, tok: 0 })

  return (
    <Page title={`LLM 호출 · ${runId}`} sub={<Link to={`/runs/${runId}`} className="text-sky-700 hover:underline">← 실행 탐색</Link>}>
      <Card className="mb-4">
        <div className="grid grid-cols-4 gap-3">
          <Stat label="호출" value={list.data?.length ?? '–'} />
          <Stat label="비용" value={`$${tot.cost.toFixed(3)}`} />
          <Stat label="LLM 시간" value={`${Math.round(tot.sec / 60)}분`} />
          <Stat label="생성 토큰" value={tot.tok.toLocaleString()} />
        </div>
      </Card>
      <div className="grid grid-cols-5 gap-4">
        <Card title="호출 목록" className="col-span-2" right={
          <select value={tag} onChange={(e) => setTag(e.target.value)} className="text-xs border border-slate-300 rounded px-1">
            <option value="">전체</option>{tags.map((t) => <option key={t}>{t}</option>)}
          </select>}>
          <Loading q={list} />
          {list.data && !list.data.length && <Empty>이 실행의 LLM 호출 기록이 없다.</Empty>}
          <div className="max-h-[680px] overflow-auto">
            <table className="w-full text-xs">
              <thead className="text-slate-500 text-left sticky top-0 bg-white"><tr><th className="py-1">#</th><th>태그</th><th>시각</th><th className="text-right">토큰</th><th className="text-right">초</th><th>템플릿 (추정)</th></tr></thead>
              <tbody>
                {rows.map((c) => (
                  <tr key={c.idx} onClick={() => setSp({ call: String(c.idx) })} className={`border-t border-slate-100 cursor-pointer hover:bg-slate-50 ${idx === c.idx ? 'bg-sky-50' : ''}`}>
                    <td className="py-1">{c.idx}</td>
                    <td>{c.tag}</td>
                    <td>{c.at?.slice(11, 19)}</td>
                    <td className="text-right tabular-nums">{c.prompt_tokens}/{c.completion_tokens}</td>
                    <td className="text-right tabular-nums">{fmt.num(c.seconds, 1)}</td>
                    <td>{c.templates.map((t) => `#${t}`).join(' ')}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
        <Card title={idx == null ? '호출 내용' : `호출 #${idx}`} className="col-span-3">
          {idx == null && <Empty>호출을 고르면 프롬프트와 응답 원문이 보인다.</Empty>}
          {idx != null && <Loading q={one} />}
          {one.data && (
            <>
              <div className="text-xs text-slate-500 mb-2">
                {one.data.tag} · {one.data.model} ({one.data.provider ?? '–'}) · 온도 {one.data.temperature ?? '–'} · 종료 {one.data.finish_reason} · 추론 토큰 {one.data.reasoning_tokens ?? '–'} · ${fmt.num(one.data.cost, 4)}
                {!!one.data.templates?.length && <> · 만든 템플릿(추정): {one.data.templates.map((t) => <Link key={t} className="text-sky-700 hover:underline mr-1" to={`/runs/${runId}?t=${t}`}>#{t}</Link>)}</>}
              </div>
              {one.data.messages.map((m, i) => <Block key={i} title={m.role} text={m.content} open={m.role === 'user'} />)}
              <Block title="응답" text={pretty(one.data.response)} open />
            </>
          )}
        </Card>
      </div>
    </Page>
  )
}
