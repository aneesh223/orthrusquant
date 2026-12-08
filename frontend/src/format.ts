const money = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', maximumFractionDigits: 0 })
const price = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', minimumFractionDigits: 2 })
const compact = new Intl.NumberFormat('en-US', { notation: 'compact', maximumFractionDigits: 1 })

export const DASH = '—'

export function formatMoney(value: number | null | undefined) {
  return value == null ? DASH : money.format(value)
}

export function formatPrice(value: number | null | undefined) {
  return value == null ? DASH : price.format(value)
}

export function formatCompact(value: number | null | undefined) {
  return value == null ? DASH : compact.format(value)
}

export function formatPct(value: number | null | undefined, { signed = false, digits = 1 } = {}) {
  if (value == null) return DASH
  const sign = signed && value > 0 ? '+' : ''
  return `${sign}${value.toFixed(digits)}%`
}

export function toneOf(value: number | null | undefined): 'up' | 'down' | 'neutral' {
  if (value == null || value === 0) return 'neutral'
  return value > 0 ? 'up' : 'down'
}

export function formatNumber(value: number | null | undefined, digits = 2) {
  return value == null ? DASH : value.toFixed(digits)
}

// Daily series come back as plain dates (2024-03-01). Parse those as local
// midnight so they don't slide back a day west of UTC.
export function parseTime(value: string) {
  return /^\d{4}-\d{2}-\d{2}$/.test(value) ? new Date(`${value}T00:00:00`) : new Date(value)
}

export function formatDate(value: string | null | undefined, opts: Intl.DateTimeFormatOptions = {}) {
  if (!value) return DASH
  return parseTime(value).toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric', ...opts })
}

export function formatAxisTime(value: string, intraday: boolean) {
  const d = parseTime(value)
  return intraday
    ? d.toLocaleTimeString('en-US', { hour: 'numeric', timeZone: 'America/New_York' })
    : d.toLocaleDateString('en-US', { month: 'short', day: 'numeric' })
}

export function timeAgo(value: string | null) {
  if (!value) return ''
  const seconds = (Date.now() - parseTime(value).getTime()) / 1000
  if (seconds < 60) return 'just now'
  const minutes = seconds / 60
  if (minutes < 60) return `${Math.floor(minutes)}m ago`
  const hours = minutes / 60
  if (hours < 24) return `${Math.floor(hours)}h ago`
  const days = hours / 24
  if (days < 30) return `${Math.floor(days)}d ago`
  return formatDate(value)
}

export function formatDuration(ms: number) {
  const total = Math.max(0, Math.floor(ms / 1000))
  const m = Math.floor(total / 60)
  const s = total % 60
  return m > 0 ? `${m}m ${String(s).padStart(2, '0')}s` : `${s}s`
}

const REGIMES: Record<string, string> = {
  STRONG_BULL: 'Strong uptrend',
  BULL: 'Uptrend',
  SIDEWAYS: 'Sideways',
  CHOPPY: 'Choppy',
  CHOPPY_SIDEWAYS: 'Choppy',
  BEAR: 'Downtrend',
  STRONG_BEAR: 'Strong downtrend',
}

export function describeRegime(regime: string | null | undefined) {
  if (!regime) return DASH
  return REGIMES[regime] ?? regime.replace(/_/g, ' ').toLowerCase().replace(/^\w/, (c) => c.toUpperCase())
}
