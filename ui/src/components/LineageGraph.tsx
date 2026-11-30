import { graphlib, layout } from '@dagrejs/dagre'
import { Background, Controls, Handle, MarkerType, Position, ReactFlow, type Edge, type Node, type NodeProps } from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import { useMemo } from 'react'
import { OP_COLORS, SELECTION_LABEL, fmt, type Lineage, type LineageNode } from '../api'

const W = 190
const H = 64

type TNode = Node<{ n: LineageNode; selected: boolean; gate: number }, 'tmpl'>

function TemplateNode({ data }: NodeProps<TNode>) {
  const { n, selected, gate } = data
  const sel = n.selection
  const ring = sel === 'selected' ? 'ring-2 ring-emerald-500' : sel ? 'ring-2 ring-amber-400' : ''
  const pass = (n.score ?? -99) >= gate
  return (
    <div className={`rounded-md bg-white border text-[10px] leading-tight shadow-sm ${ring} ${selected ? 'outline outline-2 outline-sky-500' : ''}`} style={{ width: W, borderColor: OP_COLORS[n.op] ?? '#94a3b8', borderLeftWidth: 5 }}>
      <Handle type="target" position={Position.Top} className="!w-1.5 !h-1.5 !bg-slate-400" />
      <div className="px-1.5 py-1">
        <div className="flex justify-between">
          <span className="font-semibold">#{n.id} <span className="font-normal text-slate-500">{n.op} · R{n.round}</span></span>
          <span className={`tabular-nums font-semibold ${pass ? 'text-emerald-600' : 'text-slate-500'}`}>{fmt.num(n.score)}</span>
        </div>
        <div className="font-mono text-slate-600 truncate" title={n.template}>{n.template}</div>
        {sel && <div className={sel === 'selected' ? 'text-emerald-700' : 'text-amber-700'}>{SELECTION_LABEL[sel] ?? sel}</div>}
      </div>
      <Handle type="source" position={Position.Bottom} className="!w-1.5 !h-1.5 !bg-slate-400" />
    </div>
  )
}

const nodeTypes = { tmpl: TemplateNode }

export default function LineageGraph({ data, selectedId, onSelect, hideIsolated }: { data: Lineage; selectedId: number | null; onSelect: (id: number) => void; hideIsolated: boolean }) {
  const gate = data.gate_t ?? 1.65
  const { nodes, edges } = useMemo(() => {
    const linked = new Set(data.edges.flatMap((e) => [e.source, e.target]))
    const keep = data.nodes.filter((n) => !hideIsolated || linked.has(n.id) || n.selection)
    const ids = new Set(keep.map((n) => n.id))
    const g = new graphlib.Graph()
    g.setGraph({ rankdir: 'TB', nodesep: 18, ranksep: 46 })
    g.setDefaultEdgeLabel(() => ({}))
    keep.forEach((n) => g.setNode(String(n.id), { width: W, height: H }))
    const es = data.edges.filter((e) => ids.has(e.source) && ids.has(e.target))
    es.forEach((e) => g.setEdge(String(e.source), String(e.target)))
    layout(g)
    const nodes: TNode[] = keep.map((n) => {
      const p = g.node(String(n.id))
      return { id: String(n.id), type: 'tmpl', position: { x: p.x - W / 2, y: p.y - H / 2 }, data: { n, selected: n.id === selectedId, gate } }
    })
    const edges: Edge[] = es.map((e) => ({
      id: `${e.source}-${e.target}`, source: String(e.source), target: String(e.target),
      markerEnd: { type: MarkerType.ArrowClosed, width: 14, height: 14 }, style: { stroke: '#94a3b8' },
    }))
    return { nodes, edges }
  }, [data, selectedId, hideIsolated, gate])

  return (
    <div style={{ height: 560 }} className="border border-slate-200 rounded">
      <ReactFlow nodes={nodes} edges={edges} nodeTypes={nodeTypes} fitView minZoom={0.1} nodesDraggable={false}
        onNodeClick={(_, n) => onSelect(Number(n.id))} proOptions={{ hideAttribution: true }}>
        <Background gap={16} color="#e2e8f0" />
        <Controls showInteractive={false} />
      </ReactFlow>
    </div>
  )
}
