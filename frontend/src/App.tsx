import { useEffect, useState } from 'react'
import { getHealth } from './api'
import { Notice } from './components/Notice'
import { AnalyzePage } from './pages/AnalyzePage'
import { BacktestPage } from './pages/BacktestPage'
import type { Health } from './types'

const TABS = [
  { id: 'analyze', label: 'Analyse' },
  { id: 'backtest', label: 'Backtest' },
] as const

type Tab = (typeof TABS)[number]['id']

const tabFromHash = (): Tab => (window.location.hash === '#/backtest' ? 'backtest' : 'analyze')

export default function App() {
  const [tab, setTab] = useState<Tab>(tabFromHash)
  const [health, setHealth] = useState<Health | 'offline' | null>(null)

  useEffect(() => {
    const onHash = () => setTab(tabFromHash())
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  useEffect(() => {
    getHealth().then(setHealth, () => setHealth('offline'))
  }, [])

  return (
    <>
      <header className="topbar">
        <div className="topbar-inner">
          <a className="brand" href="#/">
            <img src="/favicon.svg" alt="" width={22} height={22} />
            Orthrus
          </a>
          <nav className="tabs">
            {TABS.map((t) => (
              <a key={t.id} href={`#/${t.id === 'analyze' ? '' : t.id}`} className="tab" aria-current={tab === t.id ? 'page' : undefined}>
                {t.label}
              </a>
            ))}
          </nav>
        </div>
      </header>

      <main className="main">
        {health === 'offline' && (
          <Notice tone="error" title="Can't reach the Orthrus server">
            Start it from the project root with <code>uvicorn api.server:app --port 8000</code>, then reload.
          </Notice>
        )}
        {health && health !== 'offline' && !health.alpaca_keys && (
          <Notice tone="warning" title="Alpaca keys missing">
            Backtests won't run, and analysis falls back to Google News only. Add <code>ALPACA_API_KEY</code>{' '}
            and <code>ALPACA_SECRET_KEY</code> to <code>.env</code> (see <code>.env.example</code>), then restart
            the server.
          </Notice>
        )}

        {/* Both pages stay mounted so a running job and its result survive switching tabs. */}
        <div hidden={tab !== 'analyze'}>
          <AnalyzePage />
        </div>
        <div hidden={tab !== 'backtest'}>
          <BacktestPage />
        </div>
      </main>

      <footer className="footer">
        For research and education. Signals are model output, not financial advice.
      </footer>
    </>
  )
}
