export function rememberTicker(list: string[], ticker: string, max = 6) {
  return [ticker, ...list.filter((t) => t !== ticker)].slice(0, max)
}
