import { AlertCircle, Ban, CheckCircle2, Loader2, XCircle } from 'lucide-react'

import { useCancelJob, usePermissions } from '@/api/queries'
import type { JobOut } from '@/api/types'
import { Button } from '@/components/ui/button'
import { Progress } from '@/components/ui/progress'
import { formatRelative } from '@/lib/utils'

const STAGE_LABEL: Record<string, string> = {
  raw_occurrences: 'Fetching occurrences',
  features: 'Extracting bioclim features',
  model: 'Training MaxEnt (spatial block CV)',
  suitability_raster: 'Projecting suitability + extrapolation diagnostics',
  bulletin: 'Rendering bulletin',
  scenarios: 'Projecting climate scenarios',
  validation: 'Evaluating reference species',
  scenario_raster: 'Projecting climate scenarios',
  hires_raster: 'Projecting high-resolution region',
  crosscheck: 'Refitting on the cross-check climate data',
  evaluation: 'Scoring model versions on independent data',
  benchmark: 'Fitting bias corrections to a virtual species',
  batch: 'Running the species of a list',
  target_groups: 'Refitting with alternative target groups',
  shared_bias: 'Estimating the shared observer bias',
  predictor_sets: 'Refitting candidate predictor sets',
  backtest: 'Fitting as-of models and replaying update policies',
  done: 'Finishing',
}

const KIND_LABEL: Record<JobOut['kind'], string> = {
  pipeline: 'Pipeline run',
  bulletin: 'Bulletin',
  scenarios: 'Scenario projection',
  validation: 'Validation suite',
  crosscheck: 'Climate cross-check',
  hires: 'High-resolution projection',
  evaluation: 'Independent evaluation',
  benchmark: 'Virtual-species benchmark',
  batch: 'Batch run (species list)',
  target_groups: 'Target-group comparison',
  shared_bias: 'Shared bias estimate',
  predictor_sets: 'Predictor-set comparison',
  backtest: 'As-of backtest',
}

/** Live progress for the latest job (SSE stream, or polling while the stream is down). */
export function JobStatusBar({ job }: Readonly<{ job: JobOut | undefined }>) {
  const cancel = useCancelJob()
  const { run } = usePermissions()
  if (!job) return null
  const active = job.status === 'queued' || job.status === 'running'
  const recentlyDone = !active && Date.now() - new Date(job.updated_ts).getTime() < 5 * 60_000
  if (!active && !recentlyDone) return null

  const stage = job.stage ? (STAGE_LABEL[job.stage] ?? job.stage) : job.status === 'queued' ? 'Queued' : 'Starting'
  return (
    <div className="rounded-xl border bg-card px-4 py-3">
      <div className="mb-2 flex items-center gap-2 text-sm">
        {active ? (
          <Loader2 className="size-4 animate-spin text-primary" />
        ) : job.status === 'succeeded' ? (
          <CheckCircle2 className="size-4 text-success" />
        ) : job.status === 'cancelled' ? (
          <Ban className="size-4 text-muted-foreground" />
        ) : (
          <AlertCircle className="size-4 text-destructive" />
        )}
        <span className="font-medium">
          {KIND_LABEL[job.kind]} ·{' '}
          {active
            ? stage
            : job.status === 'succeeded'
              ? 'completed'
              : job.status === 'cancelled'
                ? 'discarded'
                : 'failed'}
        </span>
        {active && run && (
          <Button
            variant="ghost"
            size="sm"
            className="h-6 px-2 text-xs"
            disabled={cancel.isPending}
            onClick={() => cancel.mutate(job.job_id)}
            title="Stop this job. A running job stops at its next safe checkpoint; records already ingested are kept."
          >
            {cancel.isPending ? <Loader2 className="animate-spin" /> : <XCircle />} Discard run
          </Button>
        )}
        <span className="ml-auto text-xs text-muted-foreground">
          {active ? `${Math.round(job.progress * 100)}%` : formatRelative(job.updated_ts)}
        </span>
      </div>
      {active && <Progress value={job.progress * 100} />}
      {job.message && (
        <p className={`mt-2 text-xs ${job.status === 'failed' ? 'text-destructive' : 'text-muted-foreground'}`}>
          {job.message}
          {job.result && typeof job.result.decision === 'string' && ` — ${job.result.decision.replaceAll('_', ' ')}`}
          {job.result && typeof job.result.verdict === 'string' && ` — ${job.result.verdict}`}
        </p>
      )}
    </div>
  )
}
