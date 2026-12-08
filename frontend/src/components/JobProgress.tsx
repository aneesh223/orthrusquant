import { useEffect, useState } from 'react'
import { formatDuration } from '../format'
import type { JobStatus } from '../types'

interface Props {
  startedAt: number
  status: JobStatus | undefined
  steps: { after: number; text: string }[]
  onCancel: () => void
}

export function JobProgress({ startedAt, status, steps, onCancel }: Props) {
  const [now, setNow] = useState(() => Date.now())

  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 500)
    return () => clearInterval(timer)
  }, [])

  const elapsed = now - startedAt
  const step = status === 'queued'
    ? 'Waiting for another run to finish…'
    : [...steps].reverse().find((s) => elapsed / 1000 >= s.after)?.text

  return (
    <div className="progress" role="status" aria-live="polite">
      <span className="spinner" aria-hidden />
      <div className="progress-text">
        <strong>{step ?? 'Starting…'}</strong>
        <span className="muted">{formatDuration(elapsed)} elapsed</span>
      </div>
      <button type="button" className="button-ghost" onClick={onCancel}>
        Stop waiting
      </button>
    </div>
  )
}
