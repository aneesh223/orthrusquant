import { useCallback, useEffect, useRef, useState } from 'react'
import { getJob } from '../api'
import type { Job } from '../types'

const POLL_MS = 1500

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))

/**
 * Starts a server job and polls it until it finishes. The last good result
 * stays in place while a new run is in progress.
 */
export function useJob<T>() {
  const [job, setJob] = useState<Job<T> | null>(null)
  const [result, setResult] = useState<T | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [startedAt, setStartedAt] = useState<number | null>(null)
  const generation = useRef(0)

  // Bumping the generation on unmount makes any in-flight poll loop exit.
  useEffect(() => {
    const gen = generation
    return () => {
      gen.current++
    }
  }, [])

  const run = useCallback(async (start: () => Promise<Job<T>>) => {
    const gen = ++generation.current
    const stale = () => gen !== generation.current

    setError(null)
    setStartedAt(Date.now())
    try {
      let current = await start()
      while (!stale()) {
        setJob(current)
        if (current.status === 'done') {
          setResult(current.result)
          break
        }
        if (current.status === 'failed') {
          setError(current.error ?? 'Something went wrong.')
          break
        }
        await sleep(POLL_MS)
        if (stale()) return
        current = await getJob<T>(current.id)
      }
    } catch (err) {
      if (!stale()) setError(err instanceof Error ? err.message : String(err))
    } finally {
      if (!stale()) setStartedAt(null)
    }
  }, [])

  const cancel = useCallback(() => {
    generation.current++
    setStartedAt(null)
  }, [])

  return {
    job,
    result,
    error,
    busy: startedAt !== null,
    startedAt,
    run,
    cancel,
  }
}
