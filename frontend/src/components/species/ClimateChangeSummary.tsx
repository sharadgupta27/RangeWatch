import type { LayerSet, ScenarioLayer, VariancePartitionOut } from '@/api/types'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { formatNumber } from '@/lib/utils'
import { mapActions } from '@/store/mapStore'

const ENSEMBLE_PREFIX = 'ensemble_'

export interface RangeChangeRow {
  scenario: ScenarioLayer
  ssp: string
  period: string
  projection: string
}

/** `<gcm>_<ssp>_<period>` → its parts (null for ensembles and other names). */
function parseScenario(name: string): [string, string, string] | null {
  if (name.startsWith(ENSEMBLE_PREFIX)) return null
  const parts = name.split('_')
  if (parts.length < 3) return null
  const period = parts.pop()!
  const ssp = parts.pop()!
  const gcm = parts.join('_')
  return gcm && ssp && period ? [gcm, ssp, period] : null
}

/**
 * One row per SSP × period with range-change metrics: the multi-GCM ensemble where one
 * exists, else the single GCM projection (members of an ensemble are summarised by it).
 */
export function rangeChangeRows(layers: LayerSet): RangeChangeRow[] {
  const scenarios = (layers.scenarios ?? []).filter((s) => s.range_change)
  const ensembleKeys = new Set(
    scenarios.filter((s) => s.gcm_ensemble).map((s) => s.name.slice(ENSEMBLE_PREFIX.length)),
  )
  const rows: RangeChangeRow[] = []
  for (const s of scenarios) {
    const e = s.gcm_ensemble
    if (e) {
      rows.push({ scenario: s, ssp: e.ssp, period: e.period, projection: `${e.n_gcms}-GCM ensemble` })
      continue
    }
    const parsed = parseScenario(s.name)
    if (parsed && ensembleKeys.has(`${parsed[1]}_${parsed[2]}`)) continue
    rows.push({
      scenario: s,
      ssp: parsed?.[1] ?? '',
      period: parsed?.[2] ?? '',
      projection: parsed?.[0] ?? s.name,
    })
  }
  return rows.sort((a, b) =>
    `${a.period} ${a.ssp} ${a.scenario.name}`.localeCompare(`${b.period} ${b.ssp} ${b.scenario.name}`),
  )
}

const signedPct = (v: number | null | undefined) =>
  v == null ? '–' : `${v > 0 ? '+' : v < 0 ? '−' : ''}${formatNumber(Math.abs(v), 1)}%`
const pct = (v: number | null | undefined) => (v == null ? '–' : `${(v * 100).toFixed(0)}%`)

/** "GCM 32% · SSP 55% · GCM × SSP 13%" from the pooled global fractions. */
export function variancePartitionText(v: VariancePartitionOut): string {
  const f = v.fractions ?? {}
  return [
    ['GCM', f.gcm],
    ['SSP', f.ssp],
    ['GCM × SSP', f.residual],
  ]
    .map(([k, x]) => `${k} ${pct(x as number | null | undefined)}`)
    .join(' · ')
}

const VARPART_COLORS: Record<string, string> = {
  gcm: 'bg-violet-500',
  ssp: 'bg-sky-500',
  residual: 'bg-slate-400',
}

export function hasClimateChangeSummary(layers: LayerSet): boolean {
  return rangeChangeRows(layers).length > 0 || (layers.variance_partition ?? []).length > 0
}

/** Range-change table per SSP × period plus the GCM / SSP variance partition (scenario card). */
export function ClimateChangeSummary({ layers }: { layers: LayerSet }) {
  const rows = rangeChangeRows(layers)
  const partitions = layers.variance_partition ?? []
  if (!hasClimateChangeSummary(layers)) return null
  const elevationReason = rows.find((r) => r.scenario.range_change?.elevation_reason)?.scenario
    .range_change?.elevation_reason
  return (
    <div className="min-w-0 space-y-3 border-t pt-3 text-xs xl:border-t-0 xl:pt-0">
      {rows.length > 0 && (
        <section className="space-y-1.5">
          <div className="font-medium">Range change vs. present</div>
          <Table aria-label="Range change per SSP and period">
            <TableHeader>
              <TableRow>
                <TableHead>SSP</TableHead>
                <TableHead>Period</TableHead>
                <TableHead>Projection</TableHead>
                <TableHead className="text-right">Gain</TableHead>
                <TableHead className="text-right">Loss</TableHead>
                <TableHead className="text-right">Net</TableHead>
                <TableHead className="text-right">Stable km²</TableHead>
                <TableHead className="text-right">Centroid shift</TableHead>
                <TableHead className="text-right">Elevation shift</TableHead>
                <TableHead className="text-right">Extrapolated</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {rows.map(({ scenario: s, ssp, period, projection }) => {
                const rc = s.range_change!
                return (
                  <TableRow key={s.id}>
                    <TableCell className="font-mono">{ssp}</TableCell>
                    <TableCell className="font-mono whitespace-nowrap">{period}</TableCell>
                    <TableCell>
                      <button
                        type="button"
                        className="text-left hover:text-primary"
                        onClick={() => mapActions.setProjection(s.id as `scenario:${string}`)}
                      >
                        {projection}
                      </button>
                    </TableCell>
                    <TableCell className="text-right font-mono">{signedPct(rc.gain_pct)}</TableCell>
                    <TableCell className="text-right font-mono">
                      {rc.loss_pct == null ? '–' : signedPct(-rc.loss_pct)}
                    </TableCell>
                    <TableCell className="text-right font-mono">{signedPct(rc.net_change_pct)}</TableCell>
                    <TableCell className="text-right font-mono">{formatNumber(rc.stable_km2)}</TableCell>
                    <TableCell className="text-right font-mono">
                      {rc.centroid_shift_km == null
                        ? '–'
                        : `${formatNumber(rc.centroid_shift_km)} km ${rc.centroid_bearing_label ?? ''}`.trim()}
                    </TableCell>
                    <TableCell
                      className="text-right font-mono"
                      title={rc.elevation_reason ?? undefined}
                    >
                      {rc.elevation_shift_m == null
                        ? 'n/a'
                        : `${rc.elevation_shift_m > 0 ? '+' : ''}${formatNumber(rc.elevation_shift_m)} m`}
                    </TableCell>
                    <TableCell className="text-right font-mono">{pct(s.extrapolated_land_fraction)}</TableCell>
                  </TableRow>
                )
              })}
            </TableBody>
          </Table>
          <p className="text-muted-foreground">
            Same model and threshold ({formatNumber(rows[0]!.scenario.range_change!.threshold, 3)}); %
            of today&apos;s suitable area; centroid = area-weighted centre of suitable cells
            (geodesic shift). Extrapolated = share of land with MESS &lt; 0 under that projection
            (any GCM for ensembles): change there is unreliable.
            {elevationReason && ` Elevation shift n/a: ${elevationReason}.`}
          </p>
        </section>
      )}
      {partitions.length > 0 && (
        <section className="space-y-1.5">
          <div className="font-medium">Where the uncertainty comes from</div>
          {partitions.map((v) => (
            <div key={v.period} className="space-y-1">
              {v.status === 'available' ? (
                <>
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono">{v.period}</span>
                    <span className="text-muted-foreground">
                      {v.levels?.gcm?.length ?? 0} GCMs × {v.levels?.ssp?.length ?? 0} SSPs
                    </span>
                  </div>
                  <div
                    className="flex h-2 w-full overflow-hidden rounded bg-muted"
                    role="img"
                    aria-label={`Variance partition ${v.period}: ${variancePartitionText(v)}`}
                  >
                    {(['gcm', 'ssp', 'residual'] as const).map((c) => (
                      <div
                        key={c}
                        className={VARPART_COLORS[c]}
                        style={{ width: `${((v.fractions?.[c] ?? 0) as number) * 100}%` }}
                      />
                    ))}
                  </div>
                  <div className="text-muted-foreground">{variancePartitionText(v)}</div>
                  <div className="flex flex-wrap gap-2">
                    {(v.layers ?? []).map((l) => (
                      <button
                        key={l.id}
                        type="button"
                        className="underline-offset-2 hover:text-primary hover:underline"
                        onClick={() => mapActions.setProjection(`product:${l.id}`)}
                      >
                        {l.id.split(':').pop()} map
                      </button>
                    ))}
                  </div>
                </>
              ) : (
                <div className="text-muted-foreground">
                  <span className="font-mono">{v.period}</span>: not partitioned — {v.reason}
                </div>
              )}
            </div>
          ))}
          <p className="text-muted-foreground">
            Share of the variance of projected suitability across GCM × SSP (two-way ANOVA, land
            area-weighted); the residual is the GCM × SSP interaction.
            {partitions.find((v) => v.model_component?.reason)?.model_component?.reason &&
              ' Model-parameter uncertainty is not included.'}{' '}
            GCMs are unweighted (model democracy).
          </p>
        </section>
      )}
      {layers.caveats?.transferability_caveat && (
        <p className="text-muted-foreground">
          <span className="font-medium">Transferability caveat.</span> {layers.caveats.transferability_caveat}
        </p>
      )}
    </div>
  )
}
