import { useId } from 'react'

export interface Option<T extends string | number> {
  value: T
  label: string
  hint?: string
  tag?: string
}

interface Props<T extends string | number> {
  label: string
  options: Option<T>[]
  value: T
  onChange: (value: T) => void
  disabled?: boolean
}

export function Segmented<T extends string | number>({ label, options, value, onChange, disabled }: Props<T>) {
  const name = useId()
  const selected = options.find((o) => o.value === value)

  return (
    <fieldset className="field" disabled={disabled}>
      <legend className="field-label">{label}</legend>
      <div className="segmented" role="radiogroup">
        {options.map((option) => (
          <label key={option.value} className="segment" data-active={option.value === value || undefined}>
            <input
              type="radio"
              name={name}
              checked={option.value === value}
              onChange={() => onChange(option.value)}
            />
            {option.label}
            {option.tag && <span className="segment-tag">{option.tag}</span>}
          </label>
        ))}
      </div>
      {selected?.hint && <p className="field-hint">{selected.hint}</p>}
    </fieldset>
  )
}
