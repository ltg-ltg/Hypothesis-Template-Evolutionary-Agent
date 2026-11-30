import { useQuery } from '@tanstack/react-query'
import type { EChartsOption } from 'echarts'
import { Fragment, useState } from 'react'
import { Link } from 'react-router-dom'
import { api2, fmt, type PoolMember } from '../api'
import Chart from '../components/Chart'
import { Card, Empty, Loading, Page, Stat } from '../components/ui'

function MemberTable({ rows, retired }: { rows: PoolMember[]; retired?: boolean }) {
  const [open, setOpen] = useState<string | null>(null)
  if (!rows.length) return <Empty>{retired ? '제거된 후보가 없다 (풀이 30개를 넘으면 오래된 것부터 빠진다).' : '없음'}</Empty>
  return (
    <table className="w-full text-sm">
      <thead className="text-xs text-slate-500 text-left">
        <tr><th className="py-1">후보</th><th>템플릿</th><th>배치</th><th>편입일</th>{retired && <th>제거일</th>}<th className="text-right">점수</th><th className="text-right">편입 시 최대 상관</th></tr>
      </thead>
      <tbody>
        {rows.map((m) => (
          <Fragment key={m.key}>
            <tr key={m.key} onClick={() => setOpen(open === m.key ? null : m.key)} className="border-t border-slate-100 cursor-pointer hover:bg-slate-50">
              <td className="py-1.5 text-xs"><Link className="text-sky-700 hover:underline" to={`/runs/${m.run_id}`} onClick={(e) => e.stopPropagation()}>{m.run_id}</Link><div className="text-slate-400">{m.candidate_id}</div></td>
              <td className="font-mono text-xs max-w-[420px] truncate" title={m.template ?? ''}>{m.sign === -1 && <span className="text-rose-600">−</span>}{m.template}</td>
              <td className="text-xs">{m.batch}</td>
              <td className="text-xs">{m.admitted_at}</td>
              {retired && <td className="text-xs">{m.retired_at}</td>}
              <td className="text-right tabular-nums">{fmt.num(m.score)}</td>
              <td className="text-right tabular-nums">{fmt.num(m.max_corr_pool)}</td>
            </tr>
            {open === m.key && (
              <tr key={`${m.key}-x`} className="bg-slate-50">
                <td colSpan={retired ? 7 : 6} className="px-2 py-2">
                  <div className="text-xs text-slate-500 mb-1">채택 수식 {m.adopted_exprs.length}개 (순위 평균{m.sign === -1 ? ', 부호 반대' : ''})</div>
                  {m.adopted_exprs.map((e) => <div key={e} className="font-mono text-xs">{e}</div>)}
                </td>
              </tr>
            )}
          </Fragment>
        ))}
      </tbody>
    </table>
  )
}

export default function PoolPage() {
  const q = useQuery({ queryKey: ['pool'], queryFn: api2.pool })
  if (!q.data) return <Page title="후보 풀 (트랙 B)"><Loading q={q} /></Page>
  const p = q.data
  const all = [...p.members, ...p.retired]
  const today = new Date().toISOString().slice(0, 10)
  const keys = all.map((m) => m.key)
  const batches = [...new Set(all.map((m) => m.batch))]
  const palette = ['#64748b', '#2563eb', '#9333ea', '#ea580c', '#0d9488', '#ca8a04', '#db2777']

  return (
    <Page title="후보 풀 (트랙 B)" sub={<>버전 {p.version} · 마지막 배치 {p.batch} · 갱신 {fmt.dt(p.updated_at)}</>}>
      <Card className="mb-4">
        <div className="grid grid-cols-4 gap-3">
          <Stat label="현재 후보" value={`${p.members.length} / 30`} />
          <Stat label="누적 제거" value={p.retired.length} hint="제거 후 2년간 같은 신호 재편입 차단" />
          <Stat label="배치 수" value={batches.length} />
          <Stat label="편입·제거 사건" value={p.history.length} />
        </div>
      </Card>

      <Card title="편입·제거 타임라인 (후보 한 줄 = 편입일 → 제거일 또는 오늘)" className="mb-4">
        <Chart
          height={Math.max(180, keys.length * 18 + 60)}
          option={{
            grid: { left: 150, right: 20, top: 30, bottom: 30 },
            tooltip: { trigger: 'item', formatter: (x: unknown) => { const d = (x as { data: { name: string; value: string[] } }).data; return `${d.name}<br/>${d.value[1]} → ${d.value[2]}` } },
            legend: { top: 0, data: batches },
            xAxis: { type: 'time' },
            yAxis: { type: 'category', data: keys, inverse: true, axisLabel: { fontSize: 9, formatter: (v: string) => v.split(':')[1] } },
            series: batches.map((b, i) => ({
              name: b, type: 'custom' as const,
              renderItem: (_: unknown, api: { value: (i: number) => number | string; coord: (v: unknown[]) => number[]; size: (v: unknown[]) => number[] }) => {
                const y = api.value(0)
                const s = api.coord([api.value(1), y])
                const e = api.coord([api.value(2), y])
                const h = api.size([0, 1])[1] * 0.6
                return { type: 'rect', shape: { x: s[0], y: s[1] - h / 2, width: Math.max(2, e[0] - s[0]), height: h }, style: { fill: palette[i % palette.length] } }
              },
              encode: { x: [1, 2], y: 0 },
              data: all.filter((m) => m.batch === b).map((m) => ({ name: m.key, value: [m.key, m.admitted_at, m.retired_at ?? today] })),
            })) as unknown as EChartsOption['series'],
          }}
        />
      </Card>

      <Card title={`현재 풀 (${p.members.length})`} className="mb-4"><MemberTable rows={p.members} /></Card>
      <Card title={`제거된 후보 (${p.retired.length})`}><MemberTable rows={p.retired} retired /></Card>
    </Page>
  )
}
