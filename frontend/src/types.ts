export type Strategy = 'value' | 'momentum'
export type Action = 'BUY' | 'SELL' | 'HOLD'

export type JobStatus = 'queued' | 'running' | 'done' | 'failed'

export interface Job<T> {
  id: string
  kind: 'analysis' | 'backtest'
  status: JobStatus
  created: number
  started: number | null
  finished: number | null
  result: T | null
  error: string | null
}

export interface Headline {
  published: string | null
  headline: string
  source: string
  tier: 'primary' | 'institutional' | 'aggregator' | 'entertainment'
  score: number | null
}

export interface Analysis {
  ticker: string
  strategy: 'VALUE' | 'MOMENTUM'
  lookback_days: number
  generated_at: string
  company: { name: string; industry: string; market_cap: string }
  scores: {
    final: number
    adjusted: number
    sentiment: number
    technical: number
    history: { time: string; score: number | null }[]
  }
  signal: {
    action: Action
    confidence: number
    regime: string
    buy_threshold: number
    sell_threshold: number
    stop_loss_pct: number | null
    take_profit_pct: number | null
    reasoning: string
    explanation: string
  }
  series: { time: string; sentiment: number | null; price: number | null; articles: number }[]
  signals: { time: string; price: number | null; type: 'BUY' | 'SELL' }[]
  news: {
    total: number
    best: Headline | null
    worst: Headline | null
    recent: Headline[]
  }
}

export interface Trade {
  time: string
  action: 'BUY' | 'SELL'
  shares: number | null
  price: number | null
  amount: number | null
  score: number | null
  cash_after: number | null
}

export interface Backtest {
  ticker: string
  strategy: 'VALUE' | 'MOMENTUM'
  start: string
  end: string
  eval_start: string
  eval_end: string
  initial_cash: number
  final_value: number
  metrics: {
    total_return_pct: number | null
    buy_hold_return_pct: number | null
    alpha_pct: number | null
    dollar_alpha: number | null
    cagr_pct: number | null
    sharpe: number | null
    max_drawdown_pct: number | null
    num_trades: number
    benchmark_ticker: string | null
    benchmark_return_pct: number | null
  }
  regimes: { initial: string; final: string }
  coverage: { pct: number | null; fallback_days: number; freshness_days: number }
  costs: { commission_bps: number | null; slippage_bps: number | null }
  params_overlap: boolean
  equity: {
    time: string
    value: number | null
    hold: number | null
    price: number | null
    score: number | null
    regime: string
  }[]
  trades: Trade[]
}

export interface Health {
  ok: boolean
  alpaca_keys: boolean
}
