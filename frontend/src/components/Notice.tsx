import type { ReactNode } from 'react'

interface Props {
  tone?: 'error' | 'warning' | 'info'
  title?: string
  children: ReactNode
}

export function Notice({ tone = 'info', title, children }: Props) {
  return (
    <div className={`notice notice-${tone}`} role={tone === 'error' ? 'alert' : undefined}>
      {title && <strong>{title}</strong>}
      <div>{children}</div>
    </div>
  )
}
