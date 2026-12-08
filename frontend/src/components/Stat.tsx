import type { ReactNode } from 'react'

interface Props {
  label: string
  value: ReactNode
  detail?: ReactNode
  tone?: 'up' | 'down' | 'neutral'
  title?: string
}

export function Stat({ label, value, detail, tone = 'neutral', title }: Props) {
  return (
    <div className="stat" title={title}>
      <span className="stat-label">{label}</span>
      <span className={`stat-value tone-${tone}`}>{value}</span>
      {detail && <span className="stat-detail">{detail}</span>}
    </div>
  )
}
