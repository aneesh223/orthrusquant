import { useEffect, useState } from 'react'

const NAMES = ['text', 'muted', 'border', 'surface', 'accent', 'buy', 'sell', 'hold', 'price', 'grid'] as const

export type ChartColors = Record<(typeof NAMES)[number], string>

function read(): ChartColors {
  const style = getComputedStyle(document.documentElement)
  return Object.fromEntries(
    NAMES.map((name) => [name, style.getPropertyValue(`--${name}`).trim()]),
  ) as ChartColors
}

// SVG attributes don't reliably resolve var(), so charts get resolved colors
// and re-render when the system switches between light and dark.
export function useChartColors() {
  const [colors, setColors] = useState(read)

  useEffect(() => {
    const media = window.matchMedia('(prefers-color-scheme: dark)')
    const update = () => setColors(read())
    media.addEventListener('change', update)
    return () => media.removeEventListener('change', update)
  }, [])

  return colors
}
