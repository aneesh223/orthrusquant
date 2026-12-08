import { useState } from 'react'
import { formatDate, formatMoney, formatPrice } from '../format'
import type { Trade } from '../types'

const PAGE = 25

export function TradesTable({ trades }: { trades: Trade[] }) {
  const [shown, setShown] = useState(PAGE)
  const newestFirst = [...trades].reverse()

  return (
    <section className="card">
      <div className="card-head">
        <h3 className="card-title">
          Trades <span className="muted">· {trades.length}</span>
        </h3>
      </div>
      {trades.length === 0 ? (
        <p className="empty">The strategy never traded in this window.</p>
      ) : (
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th>Date</th>
                <th>Action</th>
                <th className="num">Shares</th>
                <th className="num">Fill price</th>
                <th className="num">Amount</th>
                <th className="num">Score</th>
                <th className="num">Cash after</th>
              </tr>
            </thead>
            <tbody>
              {newestFirst.slice(0, shown).map((t, i) => (
                <tr key={`${t.time}-${i}`}>
                  <td>{formatDate(t.time)}</td>
                  <td>
                    <span className={`pill pill-${t.action === 'BUY' ? 'up' : 'down'}`}>{t.action}</span>
                  </td>
                  <td className="num">{t.shares == null ? '—' : +t.shares.toFixed(4)}</td>
                  <td className="num">{formatPrice(t.price)}</td>
                  <td className="num">{formatMoney(t.amount)}</td>
                  <td className="num">{t.score?.toFixed(2) ?? '—'}</td>
                  <td className="num">{formatMoney(t.cash_after)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {shown < trades.length && (
        <button type="button" className="button-ghost show-more" onClick={() => setShown((n) => n + PAGE)}>
          Show {Math.min(PAGE, trades.length - shown)} more
        </button>
      )}
    </section>
  )
}
