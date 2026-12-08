interface Props {
  score: number
  sell: number
  buy: number
}

const pos = (v: number) => `${(Math.min(10, Math.max(0, v)) / 10) * 100}%`

/**
 * 0–10 track split into sell / hold / buy zones, with a marker for the score.
 * The buy check runs first in logic.py, so when the adaptive thresholds cross
 * (buy below sell) the buy zone wins and there is no hold zone.
 */
export function ScoreGauge({ score, sell, buy }: Props) {
  const sellEnd = Math.min(sell, buy)

  return (
    <div className="gauge">
      <div className="gauge-track">
        <div className="gauge-zone zone-sell" style={{ left: 0, width: pos(sellEnd) }} />
        <div className="gauge-zone zone-hold" style={{ left: pos(sellEnd), width: `calc(${pos(buy)} - ${pos(sellEnd)})` }} />
        <div className="gauge-zone zone-buy" style={{ left: pos(buy), right: 0 }} />
        <div className="gauge-marker" style={{ left: pos(score) }}>
          <span>{score.toFixed(2)}</span>
        </div>
      </div>
      {/* Thresholds can sit very close together, so sell hangs left of its tick and buy right. */}
      <div className="gauge-scale">
        <span className="gauge-label-sell" style={{ left: pos(sellEnd) }}>
          {sell < buy ? `Sell ≤ ${sell.toFixed(2)}` : `Sell < ${buy.toFixed(2)}`}
        </span>
        <span className="gauge-label-buy" style={{ left: pos(buy) }}>Buy ≥ {buy.toFixed(2)}</span>
      </div>
    </div>
  )
}
