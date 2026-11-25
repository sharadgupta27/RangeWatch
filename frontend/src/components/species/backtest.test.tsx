import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import type { BacktestPolicy } from '@/api/types'
import { backtestSeries } from '@/components/charts/BacktestChart'

import { BacktestPolicyTable } from './BacktestCard'

const metrics = (rate: number, cbi: number) => ({
  window: [2005, 2010],
  n_records: 100,
  n_cells: 40,
  n_presences: 100,
  auc: 0.7,
  cbi,
  sensitivity: 0.9,
  n_new_cells: 20,
  new_cell_detection_rate: rate,
  extrapolation: null,
})

const policies: BacktestPolicy[] = [
  {
    policy: 'static',
    n_retrains: 1,
    retrain_cutoffs: [2005],
    mean_new_cell_detection_next: 0.5,
    mean_cbi_next: 0.41,
    mean_omission_mess_extrapolated: 0.6,
    mean_omission_mess_not_extrapolated: 0.2,
    steps: [
      {
        cutoff: 2005,
        model_cutoff: 2005,
        retrained: true,
        decision: 'initial training',
        next: metrics(0.5, 0.4),
      },
      {
        cutoff: 2010,
        model_cutoff: 2005,
        retrained: false,
        decision: 'frozen',
        next: null,
      },
    ],
  },
  {
    policy: 'trigger',
    n_retrains: 2,
    retrain_cutoffs: [2005, 2010],
    mean_new_cell_detection_next: 0.8,
    mean_cbi_next: 0.62,
    steps: [
      {
        cutoff: 2005,
        model_cutoff: 2005,
        retrained: true,
        decision: 'initial training',
        next: metrics(0.5, 0.4),
      },
      {
        cutoff: 2010,
        model_cutoff: 2010,
        retrained: true,
        decision: 'delta',
        next: metrics(0.9, 0.8),
      },
    ],
  },
]

describe('backtest views', () => {
  it('builds one chart row per cutoff with a value per policy', () => {
    expect(backtestSeries(policies, 'new_cell_detection_rate')).toEqual([
      { cutoff: 2005, static: 0.5, trigger: 0.5 },
      { cutoff: 2010, static: null, trigger: 0.9 },
    ])
  })

  it('shows retrain counts against skill per policy', () => {
    render(<BacktestPolicyTable policies={policies} />)
    expect(screen.getByText('static')).toBeInTheDocument()
    expect(screen.getByText('2')).toBeInTheDocument()
    expect(screen.getByText('80%')).toBeInTheDocument()
    expect(screen.getByText('0.620')).toBeInTheDocument()
    expect(screen.getByText('60% / 20%')).toBeInTheDocument()
  })
})
