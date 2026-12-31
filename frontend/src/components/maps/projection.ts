/** Which rasters the projection map can show, and how they are grouped in its controls. */
import type { LayerSet, RasterLayer, ScenarioLayer } from '@/api/types'
import {
  DIAGNOSTIC_LAYER_IDS,
  isDiagnosticLayer,
  type OverlaySource,
  type ProjectionLayerId,
} from '@/store/mapStore'

/** MESS plus the advanced diagnostics, in the order offered by the map's diagnostic picker. */
export function diagnosticLayers(layers: LayerSet): RasterLayer[] {
  const all = [...(layers.mess ? [layers.mess] : []), ...(layers.diagnostics ?? [])]
  return DIAGNOSTIC_LAYER_IDS.flatMap((id) => all.filter((l) => l.id === id))
}

/** Further map products (binary maps, limiting factor, agreement, change, survey priority),
 * plus each scenario's present → scenario change map, each GCM ensemble's agreement and
 * between-GCM spread (SD) maps, and the per-period variance-partition maps. */
export function productLayers(layers: LayerSet): RasterLayer[] {
  return [
    ...(layers.products ?? []),
    ...(layers.scenarios ?? []).flatMap((s) => [
      ...(s.change ? [s.change] : []),
      ...(s.gcm_ensemble?.agreement ? [s.gcm_ensemble.agreement] : []),
      ...(s.gcm_ensemble?.sd ? [s.gcm_ensemble.sd] : []),
    ]),
    ...(layers.variance_partition ?? []).flatMap((v) => v.layers ?? []),
  ]
}

const SCENARIO_PRODUCT_PREFIXES = ['change:', 'gcm-agreement:', 'gcm-sd:'] as const

/** The scenario a scenario-derived product (change:<name>, gcm-agreement:<name>,
 * gcm-sd:<name>) belongs to. */
export function productScenario(layers: LayerSet, pid: string) {
  const prefix = SCENARIO_PRODUCT_PREFIXES.find((p) => pid.startsWith(p))
  if (prefix === undefined) return undefined
  const name = pid.slice(prefix.length)
  return layers.scenarios?.find((s) => s.id === `scenario:${name}`) ?? null
}

/**
 * The raster shown for a projection choice, plus the extrapolation overlay that belongs to it:
 * scenarios carry their own MESS mask and consensus (future climates extrapolate more than the
 * present). The consensus overlay is used when chosen and available, else the MESS mask.
 */
export function resolveProjection(
  layers: LayerSet,
  id: ProjectionLayerId,
  overlaySource: OverlaySource = 'mess',
): { base: RasterLayer | null; extrapolation: RasterLayer | null } {
  const consensus = overlaySource === 'consensus'
  if (id.startsWith('product:')) {
    const pid = id.slice('product:'.length)
    const sc = productScenario(layers, pid)
    if (sc !== undefined) {
      // A scenario's products carry that scenario's own extrapolation mask (for a GCM
      // ensemble: MESS < 0 under any GCM).
      const base = pid.startsWith('change:')
        ? sc?.change
        : pid.startsWith('gcm-sd:')
          ? sc?.gcm_ensemble?.sd
          : sc?.gcm_ensemble?.agreement
      return { base: base ?? null, extrapolation: (consensus && sc?.consensus) || sc?.extrapolation || null }
    }
    if (pid.startsWith('varpart:')) {
      // Variance-partition maps carry the mask of MESS < 0 under any projection of the period.
      const vp = layers.variance_partition?.find((v) => (v.layers ?? []).some((l) => l.id === pid))
      return {
        base: vp?.layers?.find((l) => l.id === pid) ?? null,
        extrapolation: vp?.extrapolation ?? null,
      }
    }
    const current = (consensus && layers.consensus_overlay) || layers.extrapolation || null
    return { base: productLayers(layers).find((l) => l.id === pid) ?? null, extrapolation: current }
  }
  if (id.startsWith('scenario:')) {
    const sc = layers.scenarios?.find((s) => s.id === id)
    return {
      base: sc?.suitability ?? null,
      extrapolation: (consensus && sc?.consensus) || sc?.extrapolation || null,
    }
  }
  if (isDiagnosticLayer(id)) {
    return { base: diagnosticLayers(layers).find((l) => l.id === id) ?? null, extrapolation: null }
  }
  const current = (consensus && layers.consensus_overlay) || layers.extrapolation || null
  if (id === 'zones') return { base: layers.zones ?? null, extrapolation: current }
  // BAM: accessibility (M) is climate-independent (no overlay); establishment (A × M) inherits
  // the current-climate extrapolation overlay of suitability.
  if (id === 'accessibility') return { base: layers.accessibility ?? null, extrapolation: null }
  if (id === 'establishment') return { base: layers.establishment ?? null, extrapolation: current }
  return { base: layers.suitability ?? null, extrapolation: current }
}

/** The groups of the projection map's view switch. */
export type ProjectionView =
  | 'suitability'
  | 'zones'
  | 'accessibility'
  | 'establishment'
  | 'extrapolation'
  | 'future'
  | 'more'

export function projectionView(id: ProjectionLayerId): ProjectionView {
  if (isDiagnosticLayer(id)) return 'extrapolation'
  if (id.startsWith('scenario:') || id.startsWith('product:varpart:')) return 'future'
  if (SCENARIO_PRODUCT_PREFIXES.some((p) => id.startsWith(`product:${p}`))) return 'future'
  if (id.startsWith('product:')) return 'more'
  return id as ProjectionView
}

/** The scenario behind a projection choice (its suitability or one of its derived maps). */
export function projectionScenario(
  layers: LayerSet,
  id: ProjectionLayerId,
): ScenarioLayer | null {
  if (id.startsWith('scenario:')) return layers.scenarios?.find((s) => s.id === id) ?? null
  if (id.startsWith('product:')) return productScenario(layers, id.slice('product:'.length)) ?? null
  return null
}

export interface ScenarioMap {
  kind: 'suitability' | 'change' | 'agreement' | 'sd'
  label: string
  id: ProjectionLayerId
}

/** The maps one scenario offers: suitability, change, and the GCM ensemble's own maps. */
export function scenarioMaps(s: ScenarioLayer): ScenarioMap[] {
  const e = s.gcm_ensemble
  return [
    { kind: 'suitability', label: 'Suitability', id: s.id as ProjectionLayerId },
    ...(s.change
      ? [{ kind: 'change', label: 'Change from present', id: `product:${s.change.id}` } as const]
      : []),
    ...(e?.agreement
      ? [{ kind: 'agreement', label: 'GCM agreement', id: `product:${e.agreement.id}` } as const]
      : []),
    ...(e?.sd ? [{ kind: 'sd', label: 'GCM spread (SD)', id: `product:${e.sd.id}` } as const] : []),
  ]
}

/** Switch scenario but keep the kind of map shown, where the new scenario has it. */
export function switchScenario(current: ProjectionLayerId, from: ScenarioLayer | null, to: ScenarioLayer) {
  const kind = from ? scenarioMaps(from).find((m) => m.id === current)?.kind : undefined
  const maps = scenarioMaps(to)
  return (maps.find((m) => m.kind === kind) ?? maps[0]!).id
}
