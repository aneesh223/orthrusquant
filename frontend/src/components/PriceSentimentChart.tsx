import { useMemo } from 'react'
import {
  Bar,
  BarChart,
  Cell,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { formatAxisTime, formatDate, formatPrice } from '../format'
import { useChartColors } from '../hooks/useChartColors'
import type { Analysis } from '../types'

interface Row {
  time: string
  sentiment: number | null
  price: number | null
  articles: number
  buyAt?: number | null
  sellAt?: number | null
}

function bucket(time: string, intraday: boolean) {
  return intraday ? time.slice(0, 13) : time.slice(0, 10)
}

function Triangle({ cx, cy, fill, down }: { cx?: number; cy?: number; fill: string; down?: boolean }) {
  if (cx == null || cy == null) return null
  const d = down ? `M${cx - 6},${cy - 9} L${cx + 6},${cy - 9} L${cx},${cy - 1} Z` : `M${cx - 6},${cy + 9} L${cx + 6},${cy + 9} L${cx},${cy + 1} Z`
  return <path d={d} fill={fill} />
}

export function PriceSentimentChart({ analysis }: { analysis: Analysis }) {
  const colors = useChartColors()
  const intraday = analysis.lookback_days <= 1

  const data = useMemo<Row[]>(() => {
    const rows: Row[] = analysis.series.map((r) => ({ ...r }))
    const index = new Map(rows.map((r, i) => [bucket(r.time, intraday), i]))
    for (const s of analysis.signals) {
      const i = index.get(bucket(s.time, intraday))
      if (i === undefined) continue
      rows[i][s.type === 'BUY' ? 'buyAt' : 'sellAt'] = s.price ?? rows[i].price
    }
    return rows
  }, [analysis, intraday])

  const hasPrice = data.some((r) => r.price != null)
  // Daily sentiment usually sits well inside ±0.3, so a fixed ±1 axis flattens it.
  const peak = Math.max(0.25, ...data.map((r) => Math.abs(r.sentiment ?? 0)))
  const range = Math.min(1, Math.ceil(peak * 4) / 4)
  const tick = { fill: colors.muted, fontSize: 12 }
  const axisTime = (v: string) => formatAxisTime(v, intraday)

  return (
    <section className="card chart-card">
      <div className="card-head">
        <h3 className="card-title">Price and news sentiment</h3>
        <div className="legend">
          <span><i style={{ background: colors.price }} /> Price</span>
          <span><i style={{ background: colors.buy }} /> Positive news</span>
          <span><i style={{ background: colors.sell }} /> Negative news</span>
        </div>
      </div>

      <ResponsiveContainer width="100%" height={300}>
        <ComposedChart data={data} syncId="analysis" margin={{ top: 8, right: 4, bottom: 0, left: 4 }}>
          <XAxis dataKey="time" tickFormatter={axisTime} tick={tick} axisLine={false} tickLine={false} minTickGap={24} />
          <YAxis yAxisId="sentiment" domain={[-range, range]} ticks={[-range, 0, range]} tick={tick} axisLine={false} tickLine={false} width={36} />
          <YAxis
            yAxisId="price"
            orientation="right"
            domain={['auto', 'auto']}
            tick={tick}
            axisLine={false}
            tickLine={false}
            width={56}
            tickFormatter={(v: number) => `$${v.toFixed(0)}`}
            hide={!hasPrice}
          />
          <ReferenceLine yAxisId="sentiment" y={0} stroke={colors.border} />
          <Tooltip content={<SeriesTooltip intraday={intraday} />} cursor={{ fill: colors.grid }} />
          <Bar yAxisId="sentiment" dataKey="sentiment" maxBarSize={18} radius={[2, 2, 2, 2]} isAnimationActive={false}>
            {data.map((r) => (
              <Cell key={r.time} fill={(r.sentiment ?? 0) >= 0 ? colors.buy : colors.sell} fillOpacity={0.45} />
            ))}
          </Bar>
          {hasPrice && (
            <Line yAxisId="price" dataKey="price" stroke={colors.price} strokeWidth={2} dot={false} connectNulls isAnimationActive={false} />
          )}
          {hasPrice && (
            <Scatter yAxisId="price" dataKey="buyAt" shape={(p: object) => <Triangle {...p} fill={colors.buy} />} isAnimationActive={false} />
          )}
          {hasPrice && (
            <Scatter yAxisId="price" dataKey="sellAt" shape={(p: object) => <Triangle {...p} fill={colors.sell} down />} isAnimationActive={false} />
          )}
        </ComposedChart>
      </ResponsiveContainer>

      <ResponsiveContainer width="100%" height={70}>
        <BarChart data={data} syncId="analysis" margin={{ top: 4, right: 60, bottom: 0, left: 40 }}>
          <XAxis dataKey="time" hide />
          <YAxis hide />
          <Tooltip content={() => null} cursor={{ fill: colors.grid }} />
          <Bar dataKey="articles" fill={colors.muted} fillOpacity={0.35} maxBarSize={18} isAnimationActive={false} />
        </BarChart>
      </ResponsiveContainer>
      <p className="chart-caption">Articles per {intraday ? 'hour' : 'day'}</p>
    </section>
  )
}

interface TooltipProps {
  active?: boolean
  payload?: { payload: Row }[]
  intraday: boolean
}

function SeriesTooltip({ active, payload, intraday }: TooltipProps) {
  const row = active ? payload?.[0]?.payload : undefined
  if (!row) return null
  const when = intraday
    ? new Date(row.time).toLocaleString('en-US', { month: 'short', day: 'numeric', hour: 'numeric', timeZone: 'America/New_York' }) + ' ET'
    : formatDate(row.time, { weekday: 'short' })

  return (
    <div className="tooltip">
      <div className="tooltip-title">{when}</div>
      {row.price != null && <div>Close <strong>{formatPrice(row.price)}</strong></div>}
      <div>Sentiment <strong>{row.sentiment == null ? '—' : row.sentiment.toFixed(2)}</strong></div>
      <div>Articles <strong>{row.articles}</strong></div>
      {row.buyAt != null && <div className="tone-up">Buy signal</div>}
      {row.sellAt != null && <div className="tone-down">Sell signal</div>}
    </div>
  )
}
