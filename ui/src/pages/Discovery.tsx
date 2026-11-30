import { useQuery } from '@tanstack/react-query'
import { Link, useParams } from 'react-router-dom'
import { api2, fmt, SELECTION_LABEL } from '../api'
import Chart from '../components/Chart'
import { Badge, Card, Empty, Loading, Page, Stat } from '../components/ui'

const KIND: Record<string, string> = { real: '실제', rehearsal: '리허설', incomplete: '미완료' }

export function DiscoveryList() {
  const q = useQuery({ queryKey: ['batches'], queryFn: api2.batches })
  return (
    <Page title="발굴 배치" sub="매월 첫째 토요일 10:00 (config/discovery.yaml). 리허설 배치는 풀을 바꾸지 않는다.">
      <Card>
        <Loading q={q} />
        {q.data && !q.data.length && <Empty>배치가 없다. 첫 배치는 2026-12-05.</Empty>}
        {!!q.data?.length && (
          <table className="w-full text-sm">
            <thead className="text-xs text-slate-500 text-left">
              <tr><th className="py-1">배치</th><th>종류</th><th>기준일</th><th className="text-right">실행</th><th className="text-right">선택</th><th className="text-right">편입</th><th className="text-right">거절</th><th className="text-right">제거</th><th className="text-right">풀</th><th className="text-right">LLM 비용</th><th>완료</th></tr>
            </thead>
            <tbody>
              {q.data.map((b) => (
                <tr key={b.batch} className="border-t border-slate-100 hover:bg-slate-50">
                  <td className="py-1.5"><Link className="text-sky-700 hover:underline" to={`/discovery/${b.batch}`}>{b.batch}</Link></td>
                  <td><Badge kind={b.kind === 'real' ? 'valid' : 'pre_forward'}>{KIND[b.kind]}</Badge></td>
                  <td>{b.as_of ?? '–'}</td>
                  <td className="text-right tabular-nums">{b.runs}{b.runs_failed ? <span className="text-rose-600"> (+{b.runs_failed} 실패)</span> : ''}</td>
                  <td className="text-right tabular-nums">{b.n_selected}</td>
                  <td className="text-right tabular-nums text-emerald-700">{b.admitted}</td>
                  <td className="text-right tabular-nums">{b.rejected}</td>
                  <td className="text-right tabular-nums">{b.retired}</td>
                  <td className="text-right tabular-nums">{b.pool_after ?? '–'}</td>
                  <td className="text-right tabular-nums">{b.llm_cost_usd == null ? '–' : `$${b.llm_cost_usd.toFixed(3)}`}</td>
                  <td className="text-xs text-slate-500">{fmt.dt(b.finished_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Card>
    </Page>
  )
}

export function DiscoveryDetail() {
  const { batch = '' } = useParams()
  const q = useQuery({ queryKey: ['batch', batch], queryFn: () => api2.batch(batch) })
  if (!q.data) return <Page title={batch}><Loading q={q} /></Page>
  const d = q.data
  const f = d.funnel
  const w = d.summary.window
  const passScore = f.pass_score ?? 0
  const afterT = passScore - (f.fail_t ?? 0) - (f.fail_coverage ?? 0) - (f.fail_sign ?? 0)
  const afterNovelty = afterT - (f.fail_novelty ?? 0)
  const selected = f.selected ?? 0
  const steps: [string, number][] = [
    ['시행 (채우기 평가)', f.trials ?? 0],
    ['후보 템플릿', f.candidates ?? 0],
    ['통과 기준 τ 이상', passScore],
    ['t 관문 통과', afterT],
    ['새로움 관문 통과', afterNovelty],
    ['선택 (실행 내 중복·상위 k)', selected],
    ['풀 편입 (마스터 풀 중복 제외)', f.admitted ?? 0],
  ]

  return (
    <Page title={`발굴 배치 ${d.batch}`} sub={<><Link to="/discovery" className="text-sky-700 hover:underline">← 배치 목록</Link> · {KIND[d.kind]}</>}>
      <Card className="mb-4">
        <div className="grid grid-cols-5 gap-3">
          <Stat label="기준일" value={<span className="text-sm">{String(d.summary.as_of ?? '–')}</span>} />
          <Stat label="학습" value={<span className="text-sm">{w ? `${w.segments.train.start} ~ ${w.segments.train.end}` : '–'}</span>} />
          <Stat label="검증" value={<span className="text-sm">{w ? `${w.segments.valid.start} ~ ${w.segments.valid.end}` : '–'}</span>} />
          <Stat label="LLM 비용" value={d.summary.llm_cost_usd == null ? '–' : `$${Number(d.summary.llm_cost_usd).toFixed(3)}`} />
          <Stat label="풀" value={`${d.summary.pool_before ?? '–'} → ${d.summary.pool_after ?? '–'}`} />
        </div>
      </Card>

      <Card title="단계별 후보 수 (모든 실행 합계)" className="mb-4">
        <Chart
          height={300}
          option={{
            grid: { left: 210, right: 60, top: 10, bottom: 20 },
            tooltip: { trigger: 'axis' },
            xAxis: { type: 'log', min: 1, logBase: 10 },
            yAxis: { type: 'category', inverse: true, data: steps.map((s) => s[0]) },
            series: [{
              type: 'bar', data: steps.map(([, v], i) => ({ value: Math.max(v, 0.9), itemStyle: { color: i === steps.length - 1 ? '#10b981' : '#64748b' } })),
              label: { show: true, position: 'right', formatter: (p: unknown) => String(steps[(p as { dataIndex: number }).dataIndex][1]) },
            }],
          }}
        />
        <div className="text-xs text-slate-500 mt-1">
          탈락: t {f.fail_t ?? 0} · 새로움 {f.fail_novelty ?? 0} · 실행 내 중복 {f.dup_corr ?? 0} · 상위 k 밖 {f.pass_not_top_k ?? 0} ·
          풀 편입 거절(현재 풀 중복 {f.admission_dup_active ?? 0}, 제거 후보 중복 {f.admission_dup_retired ?? 0}) · 가로축 로그
        </div>
      </Card>

      <div className="grid grid-cols-2 gap-4 mb-4">
        <Card title="실행">
          <table className="w-full text-sm">
            <thead className="text-xs text-slate-500 text-left"><tr><th className="py-1">실행</th><th className="text-right">후보</th><th className="text-right">τ 통과</th><th className="text-right">선택</th><th className="text-right">τ</th><th className="text-right">비용</th><th className="text-right">시간</th></tr></thead>
            <tbody>
              {d.runs.map((r) => (
                <tr key={r.run_id} className="border-t border-slate-100">
                  <td className="py-1.5"><Link className="text-sky-700 hover:underline" to={`/runs/${r.run_id}`}>{r.run_id}</Link></td>
                  <td className="text-right tabular-nums">{r.candidates}</td>
                  <td className="text-right tabular-nums">{r.pass_score}</td>
                  <td className="text-right tabular-nums">{r.selected}</td>
                  <td className="text-right tabular-nums">{fmt.num(r.threshold, 3)}</td>
                  <td className="text-right tabular-nums">{r.llm_cost == null ? '–' : `$${r.llm_cost.toFixed(3)}`}</td>
                  <td className="text-right tabular-nums">{r.seconds == null ? '–' : `${Math.round(r.seconds / 60)}분`}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
        <Card title="풀 편입 결정">
          {!d.summary.admitted?.length && !d.summary.rejected?.length && <Empty>편입 대상이 없었다.</Empty>}
          {d.summary.admitted?.map((k) => <div key={k} className="text-sm"><Badge kind="valid">편입</Badge> <span className="font-mono text-xs">{k}</span></div>)}
          {d.summary.rejected?.map((r) => (
            <div key={r.key} className="text-sm"><Badge kind="late">거절</Badge> <span className="font-mono text-xs">{r.key}</span>
              <span className="text-xs text-slate-500"> ← {r.dup_of_status === 'retired' ? '제거 후보' : '현재 풀'} {r.dup_of} (|ρ| {fmt.num(r.corr)})</span></div>
          ))}
          {d.summary.retired?.map((k) => <div key={k} className="text-sm"><Badge kind="missed">제거</Badge> <span className="font-mono text-xs">{k}</span></div>)}
        </Card>
      </div>

      <Card title={`점수 통과 후보 (${d.candidates.length})`}>
        <table className="w-full text-sm">
          <thead className="text-xs text-slate-500 text-left"><tr><th className="py-1">실행</th><th>템플릿</th><th className="text-right">점수</th><th className="text-right">t</th><th className="text-right">제거 후 t</th><th>결과</th></tr></thead>
          <tbody>
            {d.candidates.map((c) => (
              <tr key={`${c.run_id}:${c.candidate_id}`} className="border-t border-slate-100">
                <td className="py-1 text-xs">{c.run_id}</td>
                <td className="font-mono text-xs">{c.template}</td>
                <td className="text-right tabular-nums">{fmt.num(c.score, 3)}</td>
                <td className="text-right tabular-nums">{fmt.num(c.t_combined)}</td>
                <td className="text-right tabular-nums">{fmt.num(c.resid_t)}</td>
                <td><Badge kind={c.status === 'selected' ? 'valid' : 'late'}>{SELECTION_LABEL[c.status] ?? c.status}</Badge></td>
              </tr>
            ))}
          </tbody>
        </table>
      </Card>
    </Page>
  )
}
