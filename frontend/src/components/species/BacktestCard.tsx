import { useTable } from '@tanstack/react-table'
import { History, Loader2, Play, TriangleAlert } from 'lucide-react'
import { useState } from 'react'

import {
  useBacktestJob,
  useBacktestReport,
  usePermissions,
  useRunBacktest,
  useSpeciesList,
} from '@/api/queries'
import type { BacktestPolicy, BacktestSpecies } from '@/api/types'
import {
  BACKTEST_METRIC_LABEL,
  BacktestChart,
  type BacktestMetric,
} from '@/components/charts/BacktestChart'
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '@/components/ui/table'
import { formatDate } from '@/lib/utils'

import { backtestColumns, backtestFeatures } from './backtestColumns'
import { JobStatusBar } from './JobStatusBar'

const DEFAULT_CUTOFFS = [2005, 2010, 2015, 2020]
const METRICS = Object.keys(BACKTEST_METRIC_LABEL) as BacktestMetric[]
const NO_POLICIES: BacktestPolicy[] = []

/** Per-policy skill table (TanStack Table) of one species. */
export function BacktestPolicyTable({ policies }: { policies: BacktestPolicy[] }) {
  const table = useTable({
    features: backtestFeatures,
    columns: backtestColumns,
    data: policies,
  })
  return (
    <Table>
      <TableHeader>
        {table.getHeaderGroups().map((g) => (
          <TableRow key={g.id} className="hover:bg-transparent">
            {g.headers.map((hd) => (
              <TableHead key={hd.id}>
                <button
                  type="button"
                  className="hover:text-foreground"
                  onClick={hd.column.getToggleSortingHandler()}
                >
                  <table.FlexRender header={hd} />
                </button>
              </TableHead>
            ))}
          </TableRow>
        ))}
      </TableHeader>
      <TableBody>
        {table.getRowModel().rows.map((row) => (
          <TableRow key={row.id}>
            {row.getAllCells().map((c) => (
              <TableCell key={c.id}>
                <table.FlexRender cell={c} />
              </TableCell>
            ))}
          </TableRow>
        ))}
      </TableBody>
    </Table>
  )
}

function SpeciesResult({ sp }: { sp: BacktestSpecies }) {
  const [metric, setMetric] = useState<BacktestMetric>('new_cell_detection_rate')
  if (sp.status !== 'evaluated') {
    return (
      <p className="text-muted-foreground">
        <span className="italic">{sp.scientific_name ?? sp.taxon_key}</span>: {sp.status}
        {sp.reason ? ` — ${sp.reason}` : ''}
      </p>
    )
  }
  const policies = sp.policies ?? NO_POLICIES
  return (
    <div className="space-y-2 rounded-lg border p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <span className="font-medium italic">{sp.scientific_name}</span>{' '}
          <span className="text-muted-foreground">
            {sp.n_dated_clean?.toLocaleString()} dated records used ·{' '}
            {sp.n_undated_excluded?.toLocaleString()} undated excluded · {sp.bioclim_version}
          </span>
        </div>
        <Select value={metric} onValueChange={(v) => setMetric(v as BacktestMetric)}>
          <SelectTrigger className="w-44" aria-label="Backtest metric">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {METRICS.map((m) => (
              <SelectItem key={m} value={m}>
                {BACKTEST_METRIC_LABEL[m]}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>
      <BacktestChart policies={policies} metric={metric} />
      <BacktestPolicyTable policies={policies} />
      <div className="flex flex-wrap gap-1.5">
        {(sp.models ?? []).map((m) => (
          <Badge
            key={m.cutoff}
            variant={m.status === 'trained' ? 'outline' : 'warning'}
            title={m.reason ?? m.background_fallback_reason ?? m.background_method ?? ''}
          >
            {m.cutoff}:{' '}
            {m.status === 'trained' ? `Model ${m.model_type}, ${m.n_presences} pres.` : 'skipped'}
          </Badge>
        ))}
      </div>
    </div>
  )
}

/** RQ1: does updating a model forecast range expansion better than a static model? */
export function BacktestCard() {
  const report = useBacktestReport()
  const job = useBacktestJob()
  const run = useRunBacktest()
  const species = useSpeciesList()
  const { run: canRun } = usePermissions()
  const [taxonKey, setTaxonKey] = useState<string>('')
  const r = report.data
  const active = job.data?.status === 'queued' || job.data?.status === 'running'
  const rawFraction: unknown = r?.trigger_rule.retrain_delta_fraction
  const fraction = typeof rawFraction === 'number' ? rawFraction : null
  return (
    <Card>
      <CardHeader className="flex flex-row flex-wrap items-start justify-between gap-3">
        <div className="space-y-1.5">
          <CardTitle className="flex items-center gap-2">
            <History className="size-4" /> As-of backtest: model-update policies
          </CardTitle>
          <CardDescription className="max-w-3xl">
            Models are refitted on the records observed up to each cutoff year and scored on the
            records observed afterwards — including newly occupied grid cells (range expansion). A
            static model, retraining at every cutoff and the production retrain trigger are compared
            on skill and on the number of retrains. Research output only: no production model
            version is created.
          </CardDescription>
        </div>
        <div className="flex items-center gap-2">
          <Select value={taxonKey} onValueChange={setTaxonKey}>
            <SelectTrigger className="w-56" aria-label="Species to backtest">
              <SelectValue placeholder="Choose a species" />
            </SelectTrigger>
            <SelectContent>
              {(species.data ?? []).map((s) => (
                <SelectItem key={s.taxon_key} value={String(s.taxon_key)}>
                  {s.scientific_name}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <Button
            size="sm"
            onClick={() =>
              run.mutate({
                taxon_keys: [Number(taxonKey)],
                cutoffs: DEFAULT_CUTOFFS,
                policies: ['static', 'fixed', 'trigger'],
              })
            }
            disabled={!canRun || !taxonKey || active || run.isPending}
          >
            {active || run.isPending ? <Loader2 className="animate-spin" /> : <Play />} Run backtest
          </Button>
        </div>
      </CardHeader>
      <CardContent className="space-y-3 text-xs">
        {job.data && <JobStatusBar job={job.data} />}
        {run.isError && <p className="text-destructive">{run.error.message}</p>}
        {!r ? (
          <p className="text-muted-foreground">Not run yet.</p>
        ) : (
          <>
            <Alert variant="warning">
              <TriangleAlert />
              <AlertTitle>Transferability caveat</AlertTitle>
              <AlertDescription>
                <p>{r.transferability_caveat}</p>
                <ul className="mt-1 list-disc space-y-0.5 pl-4">
                  {r.caveats.slice(1).map((c) => (
                    <li key={c}>{c}</li>
                  ))}
                </ul>
              </AlertDescription>
            </Alert>
            <p className="text-muted-foreground">
              Cutoffs {(r.request.cutoffs ?? []).join(', ')} · trigger replays the production rule
              {fraction != null ? ` (> ${(fraction * 100).toFixed(0)} % new records` : ''}
              {fraction != null ? ' or records outside the suitability envelope)' : ''} ·{' '}
              {formatDate(r.created_ts, true)}
            </p>
            {r.species.map((sp) => (
              <SpeciesResult key={sp.taxon_key} sp={sp} />
            ))}
          </>
        )}
      </CardContent>
    </Card>
  )
}
