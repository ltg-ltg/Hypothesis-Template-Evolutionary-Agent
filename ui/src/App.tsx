import { NavLink, Route, Routes } from 'react-router-dom'
import { DiscoveryDetail, DiscoveryList } from './pages/Discovery'
import Forward from './pages/Forward'
import LlmCalls from './pages/LlmCalls'
import PoolPage from './pages/PoolPage'
import Home from './pages/Home'
import RunExplorer from './pages/RunExplorer'
import Runs from './pages/Runs'

const NAV = [
  { to: '/', label: '운영 홈', end: true },
  { to: '/forward', label: '전진 성과' },
  { to: '/pool', label: '후보 풀' },
  { to: '/discovery', label: '발굴 배치' },
  { to: '/runs', label: '실행 탐색' },
]

export default function App() {
  return (
    <div className="flex h-full">
      <aside className="w-48 shrink-0 bg-slate-900 text-slate-200 flex flex-col">
        <div className="px-4 py-5 border-b border-slate-700">
          <div className="text-sm font-semibold text-white">Template Evolution</div>
          <div className="text-xs text-slate-400">Agent UI</div>
        </div>
        <nav className="flex flex-col p-2 gap-1">
          {NAV.map((n) => (
            <NavLink
              key={n.to}
              to={n.to}
              end={n.end}
              className={({ isActive }) =>
                `rounded px-3 py-2 text-sm ${isActive ? 'bg-slate-700 text-white' : 'hover:bg-slate-800'}`
              }
            >
              {n.label}
            </NavLink>
          ))}
        </nav>
        <div className="mt-auto p-4 text-[11px] text-slate-500">읽기 전용 · 127.0.0.1</div>
      </aside>
      <main className="flex-1 overflow-auto">
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/forward" element={<Forward />} />
          <Route path="/runs" element={<Runs />} />
          <Route path="/runs/:runId" element={<RunExplorer />} />
          <Route path="/runs/:runId/llm" element={<LlmCalls />} />
          <Route path="/pool" element={<PoolPage />} />
          <Route path="/discovery" element={<DiscoveryList />} />
          <Route path="/discovery/:batch" element={<DiscoveryDetail />} />
        </Routes>
      </main>
    </div>
  )
}
