import type { EChartsOption } from 'echarts'
import ReactECharts from 'echarts-for-react'

export default function Chart({ option, height = 260, onClick }: { option: EChartsOption; height?: number; onClick?: (p: { dataIndex: number; seriesName?: string; data?: unknown }) => void }) {
  return (
    <ReactECharts
      option={{ animation: false, grid: { left: 48, right: 16, top: 28, bottom: 32 }, textStyle: { fontFamily: 'inherit' }, ...option }}
      style={{ height }}
      notMerge
      onEvents={onClick ? { click: onClick } : undefined}
    />
  )
}
