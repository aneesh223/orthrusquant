import type { FormEvent } from 'react'
import { startAnalysis } from '../api'
import { JobProgress } from '../components/JobProgress'
import { NewsList } from '../components/NewsList'
import { Notice } from '../components/Notice'
import { PriceSentimentChart } from '../components/PriceSentimentChart'
import { ScoreBreakdown } from '../components/ScoreBreakdown'
import { Segmented, type Option } from '../components/Segmented'
import { SignalCard } from '../components/SignalCard'
import { TickerInput } from '../components/TickerInput'
import { useJob } from '../hooks/useJob'
import { rememberTicker } from '../tickers'
import { useStoredState } from '../hooks/useStoredState'
import type { Analysis, Strategy } from '../types'

const STRATEGIES: Option<Strategy>[] = [
  {
    value: 'momentum',
    label: 'Momentum',
    hint: 'Swing trading. Follows trends with MACD, RSI and moving-average crosses, weighted by news sentiment.',
  },
  {
    value: 'value',
    label: 'Value',
    hint: 'Buy the dip. Looks for prices stretched below their usual range while the news holds up.',
  },
]

type Timeframe = '1D' | '5D' | '1M' | '6M' | 'YTD' | '1Y'

const TIMEFRAMES: Record<Strategy, Option<Timeframe>[]> = {
  momentum: [
    { value: '1D', label: '1D', hint: 'Intraday, hour by hour.' },
    { value: '5D', label: '5D', hint: 'Short-term swings over the last week.' },
    { value: '1M', label: '1M', tag: 'Recommended', hint: 'The last month. Best balance of signal and noise.' },
    { value: '6M', label: '6M', hint: 'Longer trends over half a year.' },
  ],
  value: [
    { value: '1M', label: '1M', hint: 'The last month.' },
    { value: '6M', label: '6M', tag: 'Recommended', hint: 'Half a year. Enough history to judge what is cheap.' },
    { value: 'YTD', label: 'YTD', hint: 'Since January 1st.' },
    { value: '1Y', label: '1Y', hint: 'A full year. Most data, slowest to react.' },
  ],
}

const RECOMMENDED: Record<Strategy, Timeframe> = { momentum: '1M', value: '6M' }

function toDays(tf: Timeframe) {
  switch (tf) {
    case '1D': return 1
    case '5D': return 5
    case '1M': return 30
    case '6M': return 180
    case '1Y': return 365
    case 'YTD': {
      const now = new Date()
      const jan1 = new Date(now.getFullYear(), 0, 1)
      return Math.max(1, Math.floor((now.getTime() - jan1.getTime()) / 864e5))
    }
  }
}

const TIMEFRAME_NAMES: Record<Timeframe, string> = {
  '1D': 'today', '5D': 'last 5 days', '1M': 'last month', '6M': 'last 6 months', YTD: 'year to date', '1Y': 'last year',
}

export function AnalyzePage() {
  const [ticker, setTicker] = useStoredState('analyze.ticker', '')
  const [strategy, setStrategy] = useStoredState<Strategy>('analyze.strategy', 'momentum')
  const [timeframe, setTimeframe] = useStoredState<Timeframe>('analyze.timeframe', RECOMMENDED.momentum)
  const [recent, setRecent] = useStoredState<string[]>('recentTickers', [])
  const { job, result, error, busy, startedAt, run, cancel } = useJob<Analysis>()

  const options = TIMEFRAMES[strategy]
  const activeTimeframe = options.some((o) => o.value === timeframe) ? timeframe : RECOMMENDED[strategy]

  function changeStrategy(next: Strategy) {
    setStrategy(next)
    if (!TIMEFRAMES[next].some((o) => o.value === timeframe)) setTimeframe(RECOMMENDED[next])
  }

  function submit(e: FormEvent) {
    e.preventDefault()
    if (!ticker || busy) return
    setRecent((list) => rememberTicker(list, ticker))
    run(() => startAnalysis({ ticker, strategy, days: toDays(activeTimeframe) }))
  }

  return (
    <div className="page">
      <form className="card form-card" onSubmit={submit}>
        <div className="form-grid">
          <TickerInput value={ticker} onChange={setTicker} recent={recent} disabled={busy} autoFocus />
          <Segmented label="Strategy" options={STRATEGIES} value={strategy} onChange={changeStrategy} disabled={busy} />
          <Segmented label="Timeframe" options={options} value={activeTimeframe} onChange={setTimeframe} disabled={busy} />
        </div>
        <div className="form-actions">
          <button type="submit" className="button" disabled={!ticker || busy}>
            {busy ? 'Analysing…' : `Analyse ${ticker || 'stock'}`}
          </button>
        </div>
      </form>

      {busy && startedAt && (
        <JobProgress
          startedAt={startedAt}
          status={job?.status}
          onCancel={cancel}
          steps={[
            { after: 0, text: 'Fetching news and prices…' },
            { after: 6, text: 'Scoring headlines and running indicators…' },
            { after: 40, text: 'Still going. The first run loads the sentiment model, which takes a while.' },
          ]}
        />
      )}

      {error && (
        <Notice tone="error" title="Analysis failed">
          {error}
        </Notice>
      )}

      {result ? (
        <AnalysisView analysis={result} stale={busy} />
      ) : (
        !busy && !error && <EmptyState />
      )}
    </div>
  )
}

function AnalysisView({ analysis, stale }: { analysis: Analysis; stale: boolean }) {
  const { company } = analysis
  const timeframe = Object.entries(TIMEFRAME_NAMES).find(([tf]) => toDays(tf as Timeframe) === analysis.lookback_days)?.[1]

  return (
    <div className="results" data-stale={stale || undefined}>
      <header className="results-head">
        <div>
          <h2>
            {company.name} <span className="muted">{analysis.ticker}</span>
          </h2>
          <p className="muted">
            {[company.industry, company.market_cap !== 'N/A' && `${company.market_cap} market cap`].filter(Boolean).join(' · ')}
          </p>
        </div>
        <p className="muted small results-meta">
          {analysis.strategy === 'VALUE' ? 'Value' : 'Momentum'} · {timeframe ?? `${analysis.lookback_days} days`}
          <br />
          Updated {new Date(analysis.generated_at).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' })}
        </p>
      </header>

      <div className="results-grid">
        <div className="stack">
          <SignalCard analysis={analysis} />
          <ScoreBreakdown scores={analysis.scores} />
        </div>
        <div className="stack">
          <PriceSentimentChart analysis={analysis} />
          <NewsList news={analysis.news} />
        </div>
      </div>
    </div>
  )
}

function EmptyState() {
  return (
    <div className="empty-state">
      <h2>Read the news and the chart in one place</h2>
      <p className="muted">
        Pick a ticker and a strategy. Orthrus pulls recent headlines, scores their tone, checks the price
        trend, and turns it into a buy, hold or sell signal with the reasoning behind it.
      </p>
    </div>
  )
}
