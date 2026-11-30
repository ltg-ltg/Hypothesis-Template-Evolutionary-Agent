import type { ReactNode } from 'react'

export function Page({ title, sub, children, actions }: { title: string; sub?: ReactNode; children: ReactNode; actions?: ReactNode }) {
  return (
    <div className="p-6 max-w-[1400px]">
      <div className="flex items-end justify-between mb-5 gap-4">
        <div>
          <h1 className="text-xl font-semibold">{title}</h1>
          {sub && <div className="text-sm text-slate-500 mt-1">{sub}</div>}
        </div>
        {actions}
      </div>
      {children}
    </div>
  )
}

export function Card({ title, children, className = '', right }: { title?: ReactNode; children: ReactNode; className?: string; right?: ReactNode }) {
  return (
    <section className={`bg-white rounded-lg border border-slate-200 shadow-sm ${className}`}>
      {title && (
        <div className="flex items-center justify-between px-4 py-2.5 border-b border-slate-100">
          <h2 className="text-sm font-medium text-slate-700">{title}</h2>
          {right}
        </div>
      )}
      <div className="p-4">{children}</div>
    </section>
  )
}

export function Stat({ label, value, hint, tone = 'default' }: { label: string; value: ReactNode; hint?: ReactNode; tone?: 'default' | 'good' | 'bad' | 'warn' }) {
  const color = { default: 'text-slate-900', good: 'text-emerald-600', bad: 'text-rose-600', warn: 'text-amber-600' }[tone]
  return (
    <div>
      <div className="text-xs text-slate-500">{label}</div>
      <div className={`text-lg font-semibold tabular-nums ${color}`}>{value}</div>
      {hint && <div className="text-xs text-slate-400 mt-0.5">{hint}</div>}
    </div>
  )
}

const BADGE: Record<string, string> = {
  valid: 'bg-emerald-100 text-emerald-700',
  late: 'bg-amber-100 text-amber-700',
  missed: 'bg-rose-100 text-rose-700',
  pre_forward: 'bg-slate-100 text-slate-600',
  성공: 'bg-emerald-100 text-emerald-700',
  '실행 중': 'bg-sky-100 text-sky-700',
  '아직 실행 안 함': 'bg-slate-100 text-slate-600',
  selected: 'bg-emerald-100 text-emerald-700',
}

export function Badge({ children, kind }: { children: ReactNode; kind?: string }) {
  const cls = (kind && BADGE[kind]) || 'bg-rose-100 text-rose-700'
  return <span className={`inline-block rounded px-1.5 py-0.5 text-xs font-medium ${cls}`}>{children}</span>
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="text-sm text-slate-400 py-8 text-center">{children}</div>
}

export function Loading({ q }: { q: { isLoading: boolean; error: unknown } }) {
  if (q.isLoading) return <Empty>불러오는 중…</Empty>
  if (q.error) return <Empty>불러오지 못했다: {String(q.error)}</Empty>
  return null
}
