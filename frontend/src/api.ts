import type { Analysis, Backtest, Health, Job, Strategy } from './types'

export class ApiError extends Error {}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch(path, {
      ...init,
      headers: { 'Content-Type': 'application/json', ...init?.headers },
    })
  } catch {
    throw new ApiError("Can't reach the Orthrus server. Is it running?")
  }

  const body = await res.json().catch(() => null)
  if (!res.ok) {
    throw new ApiError(errorMessage(body) ?? `Request failed (${res.status})`)
  }
  return body as T
}

// FastAPI returns { detail: string } or { detail: [{ msg, loc }] } for validation errors.
function errorMessage(body: unknown): string | null {
  if (!body || typeof body !== 'object' || !('detail' in body)) return null
  const { detail } = body as { detail: unknown }
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail) && detail.length > 0) {
    return detail.map((d) => String(d.msg).replace(/^Value error, /, '')).join('. ')
  }
  return null
}

export const getHealth = () => request<Health>('/api/health')

export const getJob = <T>(id: string) => request<Job<T>>(`/api/jobs/${id}`)

export const startAnalysis = (params: { ticker: string; strategy: Strategy; days: number }) =>
  request<Job<Analysis>>('/api/analysis', { method: 'POST', body: JSON.stringify(params) })

export interface BacktestParams {
  ticker: string
  strategy: Strategy
  cash: number
  days?: number
  start?: string
  end?: string
  benchmark?: string
}

export const startBacktest = (params: BacktestParams) =>
  request<Job<Backtest>>('/api/backtests', { method: 'POST', body: JSON.stringify(params) })
