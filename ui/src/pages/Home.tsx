import { useQueries, useQuery } from '@tanstack/react-query'
import { api, fmt, type Track } from '../api'
import Chart from '../components/Chart'
import { Badge, Card, Empty, Loading, Page, Stat } from '../components/ui'

const TASK_LABEL: Record<string, string> = {
  'TemplateEvolution-Ingest-Daily': '일일 수집',
  'TemplateEvolution-Weekly': '주간 전진 기록',
  'TemplateEvolution-Discover-Monthly': '월간 발굴',
}

function cumulative(xs: (number | undefined)[]) {
  let acc = 1
  return xs.map((x) => {
    acc *= 1 + (x ?? 0)
    return +(acc - 1).toFixed(6)
  })
}

export default function Home() {
  const q = useQuery({ queryKey: ['status'], queryFn: api.status, refetchInterval: 60_000 })
  const perf = useQueries({ queries: (['A', 'B'] as Track[]).map((t) => ({ queryKey: ['perf', t], queryFn: () => api.performance(t) })) })
  if (!q.data) return <Page title="운영 홈"><Loading q={q} /></Page>
  const s = q.data
  const series = (['A', 'B'] as Track[]).map((t, i) => {
    const w = (perf[i].data?.weekly ?? []).filter((r) => r.status === 'valid' && r.realized)
    return { t, dates: w.map((r) => r.entry_date ?? r.signal_date), cum: cumulative(w.map((r) => r.excess_net)) }
  })
  const hasPerf = series.some((x) => x.dates.length > 0)

  return (
    <Page title="운영 홈" sub={<>데이터 최신일 <b>{s.panel.end ?? '–'}</b> · 패널 빌드 {fmt.dt(s.panel.built_at)}</>}>
      <div className="grid grid-cols-3 gap-4 mb-4">
        {s.tasks.map((t) => (
          <Card key={t.name} title={TASK_LABEL[t.name] ?? t.name} right={<Badge kind={t.result_text ?? ''}>{t.result_text ?? '–'}</Badge>}>
            <div className="grid grid-cols-2 gap-3">
              <Stat label="마지막 실행" value={<span className="text-sm">{fmt.dt(t.last)}</span>} />
              <Stat label="다음 실행" value={<span className="text-sm">{fmt.dt(t.next)}</span>} />
            </div>
            <div className="text-xs text-slate-400 mt-2">상태 {t.state} · 절전 깨우기 {t.wake ? '켜짐' : '꺼짐'}</div>
          </Card>
        ))}
      </div>

      <div className="grid grid-cols-2 gap-4 mb-4">
        {(['A', 'B'] as Track[]).map((t) => {
          const p = s.performance[t] ?? {}
          const r = s.latest_records[t]
          const n = p.valid_realized_weeks ?? 0
          return (
            <Card key={t} title={t === 'A' ? '트랙 A · 동결 후보' : '트랙 B · 동결 + 발굴 풀'} right={<span className="text-xs text-slate-500">{p.verdict ?? '기록 없음'}</span>}>
              <div className="grid grid-cols-4 gap-3">
                <Stat label="유효 실현 주" value={`${n} / 104`} />
                <Stat label="누적 순초과" value={fmt.pct(p.cumulative_excess_net)} tone={(p.cumulative_excess_net ?? 0) >= 0 ? 'good' : 'bad'} />
                <Stat label="IR (순)" value={fmt.num(p.ir_net)} />
                <Stat label="NW t" value={fmt.num(p.ir_net_t)} hint="10주부터" />
              </div>
              <div className="mt-3 h-1.5 bg-slate-100 rounded">
                <div className="h-1.5 bg-slate-500 rounded" style={{ width: `${Math.min(100, (n / 104) * 100)}%` }} />
              </div>
              <div className="text-xs text-slate-500 mt-3">
                최근 기록: {r ? <>{r.signal_date} <Badge kind={r.status}>{r.status}</Badge> · {r.n_holdings ?? '–'}종목 · 후보 {r.n_candidates}개</> : '없음'}
              </div>
            </Card>
          )
        })}
      </div>

      <Card title="누적 순초과수익 (valid 기록만)" className="mb-4">
        {hasPerf ? (
          <Chart
            option={{
              tooltip: { trigger: 'axis', valueFormatter: (v) => `${((v as number) * 100).toFixed(2)}%` },
              legend: { top: 0 },
              xAxis: { type: 'category', data: series[0].dates.length >= series[1].dates.length ? series[0].dates : series[1].dates },
              yAxis: { type: 'value', axisLabel: { formatter: (v: number) => `${(v * 100).toFixed(1)}%` } },
              series: series.map((x) => ({ name: `트랙 ${x.t}`, type: 'line', data: x.cum, showSymbol: false })),
            }}
          />
        ) : (
          <Empty>아직 실현된 전진 기록이 없다. 첫 기록 2026-12-06, 첫 실현은 2026-12-14 청산 뒤.</Empty>
        )}
      </Card>

      <div className="grid grid-cols-3 gap-4">
        {(['weekly', 'daily', 'discover'] as const).map((k) => (
          <Card key={k} title={`로그 · ${k}`} right={<span className="text-xs text-slate-400">{s.logs[k].file ?? '없음'}</span>}>
            <pre className="text-[11px] leading-4 text-slate-600 whitespace-pre-wrap break-all max-h-56 overflow-auto">
              {s.logs[k].lines.join('\n') || '–'}
            </pre>
          </Card>
        ))}
      </div>
    </Page>
  )
}
