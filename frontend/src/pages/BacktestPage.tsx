import { useState, type FormEvent } from 'react'
import { startBacktest, type BacktestParams } from '../api'
import { EquityChart } from '../components/EquityChart'
import { JobProgress } from '../components/JobProgress'
import { Notice } from '../components/Notice'
import { Segmented, type Option } from '../components/Segmented'
import { Stat } from '../components/Stat'
import { TickerInput } from '../components/TickerInput'
import { TradesTable } from '../components/TradesTable'
import { formatDate, formatMoney, formatNumber, formatPct, toneOf } from '../format'
import { useJob } from '../hooks/useJob'
import { rememberTicker } from '../tickers'
import { useStoredState } from '../hooks/useStoredState'
import type { Backtest, Strategy } from '../types'

const STRATEGIES: Option<Strategy>[] = [
  { value: 'momentum', label: 'Momentum', hint: 'Needs about 10 months of warm-up for the 200-day average, so give it 3+ years.' },
  { value: 'value', label: 'Value', hint: 'Mean reversion plays out slowly. 5–10 years covers full market cycles.' },
]

type Period = 365 | 1095 | 1825 | 3650 | 'custom'
const RECOMMENDED: Record<Strategy, Period> = { momentum: 1825, value: 3650 }

function periodOptions(strategy: Strategy): Option<Period>[] {
  const tag = (p: Period) => (RECOMMENDED[strategy] === p ? 'Recommended' : undefined)
  return [
    { value: 365, label: '1Y', tag: tag(365) },
    { value: 1095, label: '3Y', tag: tag(1095) },
    { value: 1825, label: '5Y', tag: tag(1825) },
    { value: 3650, label: '10Y', tag: tag(3650) },
    { value: 'custom', label: 'Custom' },
  ]
}

const today = () => new Date().toISOString().slice(0, 10)

export function BacktestPage() {
  const [ticker, setTicker] = useStoredState('backtest.ticker', '')
  const [strategy, setStrategy] = useStoredState<Strategy>('backtest.strategy', 'momentum')
  const [period, setPeriod] = useState<Period>(RECOMMENDED[strategy])
  const [start, setStart] = useState('2019-01-01')
  const [end, setEnd] = useState('2024-12-31')
  const [cash, setCash] = useStoredState('backtest.cash', '10000')
  const [benchmark, setBenchmark] = useStoredState('backtest.benchmark', '')
  const [recent, setRecent] = useStoredState<string[]>('recentTickers', [])
  const [formError, setFormError] = useState<string | null>(null)
  const { job, result, error, busy, startedAt, run, cancel } = useJob<Backtest>()

  function changeStrategy(next: Strategy) {
    setStrategy(next)
    if (period !== 'custom') setPeriod(RECOMMENDED[next])
  }

  function submit(e: FormEvent) {
    e.preventDefault()
    if (!ticker || busy) return

    const amount = Number(cash.replace(/[,$\s]/g, ''))
    if (!Number.isFinite(amount) || amount <= 0) return setFormError('Starting cash should be a positive amount.')
    if (period === 'custom') {
      if (!start || !end) return setFormError('Pick both a start and an end date.')
      if (start >= end) return setFormError('The start date needs to be before the end date.')
      if (end > today()) return setFormError("The end date can't be in the future.")
    }
    setFormError(null)

    const params: BacktestParams = { ticker, strategy, cash: amount, benchmark: benchmark || undefined }
    if (period === 'custom') Object.assign(params, { start, end })
    else params.days = period

    setRecent((list) => rememberTicker(list, ticker))
    run(() => startBacktest(params))
  }

  return (
    <div className="page">
      <form className="card form-card" onSubmit={submit}>
        <div className="form-grid">
          <TickerInput value={ticker} onChange={setTicker} recent={recent} disabled={busy} />
          <Segmented label="Strategy" options={STRATEGIES} value={strategy} onChange={changeStrategy} disabled={busy} />
          <Segmented label="Period" options={periodOptions(strategy)} value={period} onChange={setPeriod} disabled={busy} />
        </div>

        <div className="form-grid form-grid-secondary">
          {period === 'custom' && (
            <div className="field field-dates">
              <span className="field-label">Dates</span>
              <div className="date-range">
                <input type="date" className="input" value={start} max={end} onChange={(e) => setStart(e.target.value)} aria-label="Start date" disabled={busy} />
                <span className="muted">to</span>
                <input type="date" className="input" value={end} min={start} max={today()} onChange={(e) => setEnd(e.target.value)} aria-label="End date" disabled={busy} />
              </div>
            </div>
          )}
          <div className="field">
            <label className="field-label" htmlFor="cash">Starting cash</label>
            <div className="input-prefix">
              <span>$</span>
              <input id="cash" className="input" inputMode="decimal" value={cash} onChange={(e) => setCash(e.target.value)} disabled={busy} />
            </div>
          </div>
          <div className="field">
            <label className="field-label" htmlFor="benchmark">
              Compare with <span className="muted">(optional)</span>
            </label>
            <input
              id="benchmark"
              className="input"
              value={benchmark}
              placeholder="e.g. SPY"
              maxLength={10}
              onChange={(e) => setBenchmark(e.target.value.toUpperCase().replace(/[^A-Z0-9.-]/g, ''))}
              disabled={busy}
            />
          </div>
        </div>

        <div className="form-actions">
          <span className="muted small">Backtests replay years of prices and news. Expect a few minutes.</span>
          <button type="submit" className="button" disabled={!ticker || busy}>
            {busy ? 'Running…' : 'Run backtest'}
          </button>
        </div>
      </form>

      {formError && <Notice tone="error">{formError}</Notice>}

      {busy && startedAt && (
        <JobProgress
          startedAt={startedAt}
          status={job?.status}
          onCancel={cancel}
          steps={[
            { after: 0, text: 'Downloading price history and news…' },
            { after: 15, text: 'Replaying the strategy day by day…' },
            { after: 180, text: 'Long backtests can take several minutes. Hang tight.' },
          ]}
        />
      )}

      {error && (
        <Notice tone="error" title="Backtest failed">
          {error}
        </Notice>
      )}

      {result ? (
        <BacktestView backtest={result} stale={busy} />
      ) : (
        !busy && !error && (
          <div className="empty-state">
            <h2>See how the strategy would have done</h2>
            <p className="muted">
              The backtest replays each trading day with only the news and prices known at the time, applies
              trading costs, and compares the result against simply buying and holding.
            </p>
          </div>
        )
      )}
    </div>
  )
}

function BacktestView({ backtest, stale }: { backtest: Backtest; stale: boolean }) {
  const m = backtest.metrics
  const beat = m.alpha_pct != null && m.alpha_pct > 0

  return (
    <div className="results" data-stale={stale || undefined}>
      <header className="results-head">
        <div>
          <h2>
            {backtest.ticker} <span className="muted">{backtest.strategy === 'VALUE' ? 'Value' : 'Momentum'} backtest</span>
          </h2>
          <p className="muted">
            {formatDate(backtest.eval_start)} – {formatDate(backtest.eval_end)} · starting with {formatMoney(backtest.initial_cash)}
          </p>
        </div>
        {m.alpha_pct != null && (
          <p className={`verdict tone-${beat ? 'up' : 'down'}`}>
            {beat ? 'Beat' : 'Trailed'} buy &amp; hold by {formatPct(Math.abs(m.alpha_pct))} points
          </p>
        )}
      </header>

      {backtest.params_overlap && (
        <Notice tone="warning" title="Results are likely optimistic">
          This window overlaps the period the strategy's settings were hand-tuned on, so it isn't a true
          out-of-sample test. Try a window that starts after the latest tuning date.
        </Notice>
      )}
      {backtest.coverage.pct != null && backtest.coverage.pct < 80 && (
        <Notice tone="info">
          Only {formatPct(backtest.coverage.pct, { digits: 0 })} of trading days had news from the previous{' '}
          {backtest.coverage.freshness_days} days. The other {backtest.coverage.fallback_days} used a neutral
          sentiment score.
        </Notice>
      )}

      <div className="stats">
        <Stat label="Final value" value={formatMoney(backtest.final_value)} detail={`from ${formatMoney(backtest.initial_cash)}`} />
        <Stat
          label="Total return"
          value={formatPct(m.total_return_pct, { signed: true })}
          tone={toneOf(m.total_return_pct)}
          detail={`Buy & hold ${formatPct(m.buy_hold_return_pct, { signed: true })}`}
        />
        <Stat
          label="Annualised"
          value={formatPct(m.cagr_pct, { signed: true })}
          tone={toneOf(m.cagr_pct)}
          title="Compound annual growth rate"
        />
        <Stat
          label="Max drawdown"
          value={formatPct(m.max_drawdown_pct == null ? null : -Math.abs(m.max_drawdown_pct))}
          tone={m.max_drawdown_pct ? 'down' : 'neutral'}
          title="Largest fall from a peak"
        />
        <Stat label="Sharpe ratio" value={formatNumber(m.sharpe)} title="Return per unit of volatility. Above 1 is good." />
        <Stat label="Trades" value={m.num_trades} detail={`${describeCosts(backtest.costs)}`} />
        {m.benchmark_ticker && (
          <Stat
            label={`vs ${m.benchmark_ticker}`}
            value={formatPct(m.benchmark_return_pct, { signed: true })}
            tone={toneOf(m.benchmark_return_pct)}
            detail="benchmark return"
          />
        )}
      </div>

      <EquityChart backtest={backtest} />
      <TradesTable trades={backtest.trades} />
    </div>
  )
}

function describeCosts({ commission_bps, slippage_bps }: Backtest['costs']) {
  const total = (commission_bps ?? 0) + (slippage_bps ?? 0)
  return total > 0 ? `${total} bps costs per trade` : 'no trading costs'
}
