import { describeRegime, formatPct } from '../format'
import type { Action, Analysis } from '../types'
import { ScoreGauge } from './ScoreGauge'

const ACTION_COPY = {
  BUY: 'Conditions favour opening or adding to a position.',
  HOLD: 'No strong edge either way right now.',
  SELL: 'Conditions favour reducing or closing a position.',
} as const

// Mirrors the plain threshold check in logic.get_trading_recommendation:
// adjusted score for buys, raw final score for sells.
function thresholdAction({ signal, scores }: Analysis): Action {
  if (scores.adjusted >= signal.buy_threshold) return 'BUY'
  if (scores.final <= signal.sell_threshold) return 'SELL'
  return 'HOLD'
}

export function SignalCard({ analysis }: { analysis: Analysis }) {
  const { signal, scores } = analysis
  const action = signal.action in ACTION_COPY ? signal.action : 'HOLD'
  const byScore = thresholdAction(analysis)

  return (
    <section className="card signal-card" data-action={action}>
      <div className="signal-head">
        <div>
          <span className="eyebrow">Signal</span>
          <div className="signal-action">{action}</div>
          <p className="muted">{ACTION_COPY[action]}</p>
        </div>
        <div className="confidence">
          <span className="eyebrow">Confidence</span>
          <strong>{Math.round(signal.confidence)}%</strong>
          <div className="meter" aria-hidden>
            <div style={{ width: `${signal.confidence}%` }} />
          </div>
        </div>
      </div>

      <ScoreGauge score={scores.adjusted} sell={signal.sell_threshold} buy={signal.buy_threshold} />

      {byScore !== action && (
        <p className="override">
          The score alone points to <strong>{byScore}</strong>, but a risk rule changed it: {signal.reasoning}
        </p>
      )}

      <dl className="facts">
        <div>
          <dt>Market regime</dt>
          <dd>{describeRegime(signal.regime)}</dd>
        </div>
        <div>
          <dt>Stop-loss</dt>
          <dd>{signal.stop_loss_pct == null ? '—' : formatPct(signal.stop_loss_pct * 100, { signed: true, digits: 0 })}</dd>
        </div>
        <div>
          <dt>Take-profit</dt>
          <dd>{signal.take_profit_pct == null ? '—' : formatPct(signal.take_profit_pct * 100, { signed: true, digits: 0 })}</dd>
        </div>
      </dl>

      {signal.reasoning && (
        <details className="reasoning">
          <summary>Why this signal?</summary>
          <p>{signal.reasoning}</p>
          {signal.explanation && <p className="muted">{signal.explanation}</p>}
        </details>
      )}
    </section>
  )
}
