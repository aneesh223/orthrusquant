import { useState } from 'react'
import { timeAgo } from '../format'
import type { Analysis, Headline } from '../types'

type Filter = 'all' | 'positive' | 'negative'

const TIER_LABEL: Record<Headline['tier'], string> = {
  primary: 'Primary source',
  institutional: 'Institutional',
  aggregator: 'Aggregator',
  entertainment: 'Entertainment',
}

const isPositive = (h: Headline) => (h.score ?? 0) > 0.1
const isNegative = (h: Headline) => (h.score ?? 0) < -0.1

export function NewsList({ news }: { news: Analysis['news'] }) {
  const [filter, setFilter] = useState<Filter>('all')

  const items = news.recent.filter((h) =>
    filter === 'positive' ? isPositive(h) : filter === 'negative' ? isNegative(h) : true,
  )
  const counts = {
    all: news.recent.length,
    positive: news.recent.filter(isPositive).length,
    negative: news.recent.filter(isNegative).length,
  }

  return (
    <section className="card">
      <div className="card-head">
        <h3 className="card-title">
          Headlines <span className="muted">· {news.total} analysed</span>
        </h3>
        <div className="tabs-small" role="tablist">
          {(['all', 'positive', 'negative'] as const).map((f) => (
            <button
              key={f}
              role="tab"
              aria-selected={filter === f}
              className="tab-small"
              onClick={() => setFilter(f)}
            >
              {f[0].toUpperCase() + f.slice(1)} <span className="muted">{counts[f]}</span>
            </button>
          ))}
        </div>
      </div>

      {(news.best || news.worst) && filter === 'all' && (
        <div className="standouts">
          {news.best && <Standout label="Most positive" item={news.best} />}
          {news.worst && <Standout label="Most negative" item={news.worst} />}
        </div>
      )}

      {items.length === 0 ? (
        <p className="empty">No {filter === 'all' ? '' : filter} headlines in this window.</p>
      ) : (
        <ul className="news">
          {items.map((h, i) => (
            <li key={`${h.published}-${i}`}>
              <ScorePill score={h.score} />
              <div className="news-body">
                <p>{h.headline}</p>
                <span className="muted">
                  {h.source} · {TIER_LABEL[h.tier] ?? h.tier} · {timeAgo(h.published)}
                </span>
              </div>
            </li>
          ))}
        </ul>
      )}
      {news.total > news.recent.length && filter === 'all' && (
        <p className="muted small">Showing the {news.recent.length} most recent.</p>
      )}
    </section>
  )
}

function Standout({ label, item }: { label: string; item: Headline }) {
  return (
    <div className="standout" data-tone={isPositive(item) ? 'up' : 'down'}>
      <span className="eyebrow">{label}</span>
      <p>{item.headline}</p>
      <span className="muted">
        {item.source} · {timeAgo(item.published)}
      </span>
    </div>
  )
}

function ScorePill({ score }: { score: number | null }) {
  const value = score ?? 0
  const tone = value > 0.1 ? 'up' : value < -0.1 ? 'down' : 'neutral'
  return (
    <span className={`pill pill-${tone}`} title="Headline sentiment, -1 to +1">
      {value > 0 ? '+' : ''}
      {value.toFixed(2)}
    </span>
  )
}
