import { Area, ComposedChart, Line, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { formatCompact, formatDate, formatMoney, formatPrice } from '../format'
import { useChartColors } from '../hooks/useChartColors'
import type { Backtest } from '../types'

type Point = Backtest['equity'][number]

export function EquityChart({ backtest }: { backtest: Backtest }) {
  const colors = useChartColors()
  const tick = { fill: colors.muted, fontSize: 12 }
  const years = (Date.parse(backtest.end) - Date.parse(backtest.start)) / (365.25 * 864e5)

  return (
    <section className="card chart-card">
      <div className="card-head">
        <h3 className="card-title">Portfolio value</h3>
        <div className="legend">
          <span><i style={{ background: colors.accent }} /> Strategy</span>
          <span><i className="dashed" style={{ borderColor: colors.muted }} /> {backtest.ticker} held from day one</span>
        </div>
      </div>
      <ResponsiveContainer width="100%" height={320}>
        <ComposedChart data={backtest.equity} margin={{ top: 8, right: 4, bottom: 0, left: 4 }}>
          <defs>
            <linearGradient id="equityFill" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={colors.accent} stopOpacity={0.18} />
              <stop offset="100%" stopColor={colors.accent} stopOpacity={0} />
            </linearGradient>
          </defs>
          <XAxis
            dataKey="time"
            tick={tick}
            axisLine={false}
            tickLine={false}
            minTickGap={40}
            tickFormatter={(v: string) =>
              formatDate(v, years > 2 ? { day: undefined, month: 'short' } : { year: undefined })
            }
          />
          <YAxis
            tick={tick}
            axisLine={false}
            tickLine={false}
            width={56}
            domain={['auto', 'auto']}
            tickFormatter={(v: number) => `$${formatCompact(v)}`}
          />
          <Tooltip content={<EquityTooltip />} cursor={{ stroke: colors.border }} />
          <Line dataKey="hold" stroke={colors.muted} strokeDasharray="4 4" strokeWidth={1.5} dot={false} isAnimationActive={false} />
          <Area dataKey="value" stroke={colors.accent} strokeWidth={2} fill="url(#equityFill)" isAnimationActive={false} />
        </ComposedChart>
      </ResponsiveContainer>
    </section>
  )
}

function EquityTooltip({ active, payload }: { active?: boolean; payload?: { payload: Point }[] }) {
  const p = active ? payload?.[0]?.payload : undefined
  if (!p) return null
  return (
    <div className="tooltip">
      <div className="tooltip-title">{formatDate(p.time, { weekday: 'short' })}</div>
      <div>Strategy <strong>{formatMoney(p.value)}</strong></div>
      <div>Buy &amp; hold <strong>{formatMoney(p.hold)}</strong></div>
      <div className="muted">
        Price {formatPrice(p.price)} · score {p.score?.toFixed(2) ?? '—'}
      </div>
    </div>
  )
}
