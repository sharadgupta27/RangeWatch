import { useSelector } from '@tanstack/react-store'

import type { LayerSet } from '@/api/types'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { Switch } from '@/components/ui/switch'
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import { resolutionLabel } from '@/lib/utils'
import {
  mapActions,
  mapStore,
  type OverlaySource,
  type ProjectionLayerId,
} from '@/store/mapStore'

import {
  diagnosticLayers,
  projectionScenario,
  projectionView,
  resolveProjection,
  scenarioMaps,
  switchScenario,
  type ProjectionView,
} from './projection'

interface Option {
  id: string
  label: string
}

function Picker({
  label,
  value,
  options,
  onChange,
}: {
  label: string
  value: string
  options: Option[]
  onChange: (id: ProjectionLayerId) => void
}) {
  return (
    <Select value={value} onValueChange={(v) => onChange(v as ProjectionLayerId)}>
      <SelectTrigger className="h-7 w-auto max-w-72 min-w-36" aria-label={label}>
        <SelectValue />
      </SelectTrigger>
      <SelectContent>
        {options.map((o) => (
          <SelectItem key={o.id} value={o.id}>
            {o.label}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  )
}

/**
 * Controls of the projection map, in two rows: which question the map answers, then the
 * choices that belong to that view only (diagnostic, scenario, product) and the overlays.
 */
export function ProjectionControls({ layers }: { layers: LayerSet }) {
  const projection = useSelector(mapStore, (s) => s.projection)
  const messOverlay = useSelector(mapStore, (s) => s.messOverlay)
  const overlaySource = useSelector(mapStore, (s) => s.overlaySource)
  const hiresOverlay = useSelector(mapStore, (s) => s.hiresOverlay)

  const view = projectionView(projection)
  const diagnostics = diagnosticLayers(layers)
  const products = layers.products ?? []
  const scenarios = layers.scenarios ?? []
  const partitions = (layers.variance_partition ?? []).flatMap((v) => v.layers ?? [])
  const scenario = projectionScenario(layers, projection)
  const { extrapolation } = resolveProjection(layers, projection, overlaySource)
  const isPartition = view === 'future' && !scenario
  const hasConsensusOverlay = scenario
    ? !!scenario.consensus
    : !isPartition && !!layers.consensus_overlay
  // The high-resolution region refines current-climate suitability only.
  const hires = projection === 'suitability' ? layers.hires : null

  const openView = (v: ProjectionView) => {
    if (v === view) return
    if (v === 'extrapolation') {
      // The consensus summarises the advanced diagnostics; older models only have MESS.
      mapActions.setProjection(diagnostics.some((l) => l.id === 'consensus') ? 'consensus' : 'mess')
    } else if (v === 'future') {
      const first = scenarios.find((s) => s.gcm_ensemble) ?? scenarios[0]
      if (first) mapActions.setProjection(first.id as ProjectionLayerId)
    } else if (v === 'more') {
      if (products[0]) mapActions.setProjection(`product:${products[0].id}`)
    } else {
      mapActions.setProjection(v)
    }
  }

  const views: { id: ProjectionView; label: string; title?: string }[] = [
    { id: 'suitability', label: 'Suitability (A)', title: layers.suitability?.description },
    { id: 'zones', label: 'Range zones', title: layers.zones?.description },
    ...(layers.accessibility
      ? [{ id: 'accessibility', label: 'Accessibility (M)', title: layers.accessibility.description } as const]
      : []),
    ...(layers.establishment
      ? [{ id: 'establishment', label: 'Establishment (A×M)', title: layers.establishment.description } as const]
      : []),
    { id: 'extrapolation', label: diagnostics.length > 1 ? 'Extrapolation' : 'MESS' },
    ...(scenarios.length > 0
      ? [{ id: 'future', label: 'Future climate', title: 'CMIP6 scenarios, change maps and GCM uncertainty' } as const]
      : []),
    ...(products.length > 0
      ? [{ id: 'more', label: 'More maps', title: 'Binary maps, limiting factor, change, survey priority' } as const]
      : []),
  ]

  return (
    <div className="space-y-2">
      <ToggleGroup
        type="single"
        value={view}
        onValueChange={(v) => v && openView(v as ProjectionView)}
        aria-label="Projection layer"
        className="flex-wrap bg-transparent shadow-none"
      >
        {views.map((v) => (
          <ToggleGroupItem key={v.id} value={v.id} title={v.title} className="px-2 whitespace-nowrap">
            {v.label}
          </ToggleGroupItem>
        ))}
      </ToggleGroup>

      <div className="flex min-h-7 flex-wrap items-center gap-x-3 gap-y-2 text-xs">
        {view === 'extrapolation' && diagnostics.length > 1 && (
          <Picker
            label="Extrapolation diagnostic"
            value={projection}
            options={diagnostics}
            onChange={mapActions.setProjection}
          />
        )}
        {view === 'more' && (
          <Picker
            label="Map product"
            value={projection}
            options={products.map((l) => ({ id: `product:${l.id}`, label: l.label }))}
            onChange={mapActions.setProjection}
          />
        )}
        {view === 'future' && (
          <>
            <Picker
              label="Climate scenario"
              value={scenario?.id ?? projection}
              options={[
                ...scenarios,
                ...partitions.map((l) => ({ id: `product:${l.id}`, label: l.label })),
              ]}
              onChange={(id) => {
                const next = scenarios.find((s) => s.id === id)
                mapActions.setProjection(next ? switchScenario(projection, scenario, next) : id)
              }}
            />
            {scenario && scenarioMaps(scenario).length > 1 && (
              <Picker
                label="Scenario map"
                value={projection}
                options={scenarioMaps(scenario)}
                onChange={mapActions.setProjection}
              />
            )}
          </>
        )}
        {view !== 'extrapolation' && view !== 'accessibility' && (
          <div className="flex items-center gap-2">
            <Tooltip>
              <TooltipTrigger asChild>
                <label className="flex items-center gap-2 whitespace-nowrap">
                  <Switch
                    checked={messOverlay}
                    onCheckedChange={mapActions.setMessOverlay}
                    aria-label="Extrapolation overlay"
                  />
                  {hasConsensusOverlay ? 'Extrapolation overlay' : 'MESS overlay'}
                </label>
              </TooltipTrigger>
              <TooltipContent>{(extrapolation ?? layers.extrapolation)?.description}</TooltipContent>
            </Tooltip>
            {hasConsensusOverlay && (
              <Select
                value={overlaySource}
                onValueChange={(v) => mapActions.setOverlaySource(v as OverlaySource)}
                disabled={!messOverlay}
              >
                <SelectTrigger className="h-7 w-28" aria-label="Overlay source">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="mess">MESS &lt; 0</SelectItem>
                  <SelectItem value="consensus">Consensus</SelectItem>
                </SelectContent>
              </Select>
            )}
          </div>
        )}
        {hires && (
          <Tooltip>
            <TooltipTrigger asChild>
              <label className="flex items-center gap-2 whitespace-nowrap">
                <Switch
                  checked={hiresOverlay}
                  onCheckedChange={mapActions.setHiresOverlay}
                  aria-label="High-resolution detail"
                />
                {resolutionLabel(hires.resolution)} detail
              </label>
            </TooltipTrigger>
            <TooltipContent>{hires.suitability.description}</TooltipContent>
          </Tooltip>
        )}
        {view === 'accessibility' && (
          <span className="text-muted-foreground">
            Independent of climate, so no extrapolation overlay applies.
          </span>
        )}
      </div>
    </div>
  )
}
