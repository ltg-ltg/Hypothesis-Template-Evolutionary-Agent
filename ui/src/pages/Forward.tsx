import { useQuery } from '@tanstack/react-query'
import { useState } from 'react'
import { api, fmt, type Track } from '../api'
import Chart from '../components/Chart'
import { Badge, Card, Empty, Loading, Page, Stat } from '../components/ui'

export default function Forward() {
  const [track, setTrack] = useState<Track>('A')
  const [date, setDate] = useState<string | null>(null)
  const perf = useQuery({ queryKey: ['perf', track], queryFn: () => api.performance(track) })
  const recs = useQuery({ queryKey: ['records', track], queryFn: () => api.records(track) })
  const rec = useQuery({ queryKey: ['record', track, date], queryFn: () => api.record(track, date!), enabled: !!date })

  const weekly = perf.data?.weekly ?? []
  const realized = weekly.filter((w) => w.realized)
  const sum = perf.data?.summary ?? {}
  let acc = 1
  const cum = realized.map((w) => {
    if (w.status === 'valid') acc *= 1 + (w.excess_net ?? 0)
    return +(acc - 1).toFixed(6)
  })

  return (
    <Page
      title="전진 성과"
      sub="계산 세부 2-1 (docs/roadmap.md). 집계·판정은 valid 기록만."
      actions={
        <div className="flex rounded border border-slate-300 overflow-hidden text-sm">
          {(['A', 'B'] as Track[]).map((t) => (
            <button key={t} onClick={() => { setTrack(t); setDate(null) }} className={`px-3 py-1.5 ${track === t ? 'bg-slate-800 text-white' : 'bg-white'}`}>
              트랙 {t}
            </button>
          ))}
        </div>
      }
    >
      <Card className="mb-4">
        <div className="grid grid-cols-6 gap-3">
          <Stat label="판정" value={<span className="text-sm">{sum.verdict ?? '–'}</span>} />
          <Stat label="유효 실현 주" value={sum.valid_realized_weeks ?? 0} />
          <Stat label="연율 순초과" value={fmt.pct(sum.excess_net_annual)} tone={(sum.excess_net_annual ?? 0) >= 0 ? 'good' : 'bad'} />
          <Stat label="IR (순)" value={fmt.num(sum.ir_net)} />
          <Stat label="NW t" value={fmt.num(sum.ir_net_t)} />
          <Stat label="평균 회전율" value={fmt.num(sum.mean_turnover, 3)} />
        </div>
      </Card>

      <Card title="주별 순초과수익 · 누적" className="mb-4">
        {realized.length ? (
          <Chart
            height={300}
            onClick={(p) => setDate(realized[p.dataIndex]?.signal_date ?? null)}
            option={{
              tooltip: { trigger: 'axis', valueFormatter: (v) => `${((v as number) * 100).toFixed(2)}%` },
              legend: { top: 0 },
              xAxis: { type: 'category', data: realized.map((w) => w.signal_date) },
              yAxis: [{ type: 'value', axisLabel: { formatter: (v: number) => `${(v * 100).toFixed(1)}%` } }, { type: 'value', axisLabel: { formatter: (v: number) => `${(v * 100).toFixed(0)}%` } }],
              series: [
                {
                  name: '주별 순초과', type: 'bar',
                  data: realized.map((w) => ({ value: w.excess_net, itemStyle: { color: w.status !== 'valid' ? '#cbd5e1' : (w.excess_net ?? 0) >= 0 ? '#10b981' : '#f43f5e' } })),
                },
                { name: '누적 (valid)', type: 'line', yAxisIndex: 1, data: cum, showSymbol: false, lineStyle: { color: '#334155' } },
              ],
            }}
          />
        ) : (
          <Empty>실현된 주가 없다 (청산일이 패널에 들어와야 실현된다).</Empty>
        )}
      </Card>

      <div className="grid grid-cols-5 gap-4">
        <Card title="기록" className="col-span-3">
          <Loading q={recs} />
          {recs.data && recs.data.length === 0 && <Empty>기록이 없다. 첫 기록은 2026-12-06(일) 20:00 자동 실행.</Empty>}
          {!!recs.data?.length && (
            <table className="w-full text-sm">
              <thead className="text-xs text-slate-500 text-left">
                <tr><th className="py-1">신호일</th><th>진입</th><th>상태</th><th className="text-right">보유</th><th className="text-right">후보</th><th className="text-right">순초과</th><th>기록 시각</th></tr>
              </thead>
              <tbody>
                {[...recs.data].reverse().map((r) => {
                  const w = weekly.find((x) => x.signal_date === r.signal_date)
                  return (
                    <tr key={r.signal_date} onClick={() => setDate(r.signal_date)} className={`border-t border-slate-100 cursor-pointer hover:bg-slate-50 ${date === r.signal_date ? 'bg-sky-50' : ''}`}>
                      <td className="py-1.5">{r.signal_date}</td>
                      <td>{r.entry_date ?? '–'}</td>
                      <td><Badge kind={r.status}>{r.status}</Badge></td>
                      <td className="text-right tabular-nums">{r.n_holdings ?? '–'}</td>
                      <td className="text-right tabular-nums">{r.n_candidates}</td>
                      <td className="text-right tabular-nums">{w?.realized ? fmt.pct(w.excess_net) : '미실현'}</td>
                      <td className="text-xs text-slate-500">{fmt.dt(r.written_at)}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          )}
        </Card>
        <Card title={date ? `보유 종목 · ${date}` : '보유 종목'} className="col-span-2">
          {!date && <Empty>기록이나 막대를 누르면 보인다.</Empty>}
          {date && <Loading q={rec} />}
          {rec.data && (
            <>
              {rec.data.reason && <div className="text-sm text-rose-600 mb-2">사유: {rec.data.reason}</div>}
              <div className="max-h-[420px] overflow-auto">
                <table className="w-full text-sm">
                  <thead className="text-xs text-slate-500 text-left sticky top-0 bg-white">
                    <tr><th className="py-1">#</th><th>종목</th><th>이름</th><th className="text-right">신호</th></tr>
                  </thead>
                  <tbody>
                    {(rec.data.holdings ?? []).map((h, i) => (
                      <tr key={h.ticker} className="border-t border-slate-100">
                        <td className="py-1 text-slate-400">{i + 1}</td>
                        <td className="tabular-nums">{h.ticker}</td>
                        <td>{h.name}</td>
                        <td className="text-right tabular-nums">{fmt.num(h.signal, 3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </Card>
      </div>
    </Page>
  )
}
