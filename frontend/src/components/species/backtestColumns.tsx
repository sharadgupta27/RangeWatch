import {
  createColumnHelper,
  createSortedRowModel,
  rowSortingFeature,
  sortFn_alphanumeric,
  sortFn_basic,
  tableFeatures,
} from '@tanstack/react-table'

import type { BacktestPolicy } from '@/api/types'
import { Badge } from '@/components/ui/badge'

export const backtestFeatures = tableFeatures({
  rowSortingFeature,
  sortedRowModel: createSortedRowModel(),
  sortFns: { basic: sortFn_basic, alphanumeric: sortFn_alphanumeric },
})

const h = createColumnHelper<typeof backtestFeatures, BacktestPolicy>()

const fmt = (v?: number | null) => (v == null ? '–' : v.toFixed(3))
const pct = (v?: number | null) => (v == null ? '–' : `${(v * 100).toFixed(0)}%`)

export const POLICY_INFO: Record<BacktestPolicy['policy'], string> = {
  static: 'trained once at the first cutoff, then frozen',
  fixed: 'retrained at every cutoff',
  trigger: 'replays the production retrain rule at each cutoff',
}

/** Per-policy skill (mean over cutoffs, next window) against its cost in retrains. */
export const backtestColumns = h.columns([
  h.accessor('policy', {
    header: 'Policy',
    sortFn: 'alphanumeric',
    cell: (i) => (
      <div>
        <Badge variant="outline">{i.getValue()}</Badge>
        <div className="mt-0.5 text-[11px] text-muted-foreground">{POLICY_INFO[i.getValue()]}</div>
      </div>
    ),
  }),
  h.accessor('n_retrains', {
    header: 'Retrains',
    sortFn: 'basic',
    cell: (i) => (
      <span className="font-mono" title={`at ${i.row.original.retrain_cutoffs.join(', ')}`}>
        {i.getValue()}
      </span>
    ),
  }),
  h.accessor('mean_new_cell_detection_next', {
    header: 'New-cell detection',
    sortFn: 'basic',
    cell: (i) => <span className="font-mono">{pct(i.getValue())}</span>,
  }),
  h.accessor('mean_cbi_next', {
    header: 'CBI',
    sortFn: 'basic',
    cell: (i) => <span className="font-mono">{fmt(i.getValue())}</span>,
  }),
  h.accessor('mean_auc_next', {
    header: 'AUC',
    sortFn: 'basic',
    cell: (i) => <span className="font-mono">{fmt(i.getValue())}</span>,
  }),
  h.accessor('mean_sensitivity_next', {
    header: 'Sensitivity',
    sortFn: 'basic',
    cell: (i) => <span className="font-mono">{pct(i.getValue())}</span>,
  }),
  h.accessor('mean_omission_mess_extrapolated', {
    header: 'Omission: MESS < 0 vs ≥ 0',
    sortFn: 'basic',
    cell: (i) => (
      <span className="font-mono">
        {pct(i.getValue())} / {pct(i.row.original.mean_omission_mess_not_extrapolated)}
      </span>
    ),
  }),
])
