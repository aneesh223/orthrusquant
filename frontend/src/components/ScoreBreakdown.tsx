import type { Analysis } from '../types'

const ROWS = [
  { key: 'sentiment', label: 'News sentiment', hint: 'Weighted tone of recent headlines' },
  { key: 'technical', label: 'Technicals', hint: 'Price indicators blended with sentiment over the period' },
  { key: 'final', label: 'Buy score', hint: 'Latest combined score the signal is built on' },
] as const

export function ScoreBreakdown({ scores }: { scores: Analysis['scores'] }) {
  return (
    <section className="card">
      <h3 className="card-title">Score breakdown</h3>
      <ul className="bars">
        {ROWS.map(({ key, label, hint }) => {
          const value = scores[key]
          return (
            <li key={key} title={hint}>
              <div className="bars-row">
                <span>{label}</span>
                <strong>
                  {value.toFixed(1)}
                  <span className="muted"> / 10</span>
                </strong>
              </div>
              <div className="meter" data-level={value >= 6 ? 'high' : value <= 4 ? 'low' : 'mid'}>
                <div style={{ width: `${Math.min(100, Math.max(0, value * 10))}%` }} />
              </div>
            </li>
          )
        })}
      </ul>
    </section>
  )
}
