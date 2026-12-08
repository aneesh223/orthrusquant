interface Props {
  value: string
  onChange: (value: string) => void
  recent: string[]
  disabled?: boolean
  autoFocus?: boolean
}

const POPULAR = ['AAPL', 'MSFT', 'NVDA', 'TSLA', 'AMZN', 'JPM']

export function TickerInput({ value, onChange, recent, disabled, autoFocus }: Props) {
  const quick = recent.length > 0 ? recent : POPULAR

  return (
    <div className="field">
      <label className="field-label" htmlFor="ticker">
        Ticker
      </label>
      <input
        id="ticker"
        className="input ticker-input"
        value={value}
        onChange={(e) => onChange(e.target.value.toUpperCase().replace(/[^A-Z0-9.-]/g, ''))}
        placeholder="e.g. AAPL"
        maxLength={10}
        autoComplete="off"
        spellCheck={false}
        disabled={disabled}
        autoFocus={autoFocus}
      />
      <div className="chips" aria-label={recent.length > 0 ? 'Recent tickers' : 'Popular tickers'}>
        <span className="chips-label">{recent.length > 0 ? 'Recent' : 'Try'}</span>
        {quick.map((t) => (
          <button key={t} type="button" className="chip" onClick={() => onChange(t)} disabled={disabled}>
            {t}
          </button>
        ))}
      </div>
    </div>
  )
}
