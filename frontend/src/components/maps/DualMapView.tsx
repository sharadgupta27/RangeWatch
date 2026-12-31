import type { PickingInfo } from '@deck.gl/core'
import { useSelector } from '@tanstack/react-store'
import { AlertTriangle, Info, Layers, Map as MapIcon } from 'lucide-react'
import { useMemo } from 'react'

import type { LayerSet, NativeRangeOut, Timeline } from '@/api/types'
import { Badge } from '@/components/ui/badge'
import { Switch } from '@/components/ui/switch'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import { isBamLayer, mapActions, mapStore } from '@/store/mapStore'

import { DeckMap } from './DeckMap'
import {
  bamLayers,
  effortLayer,
  hiresLayers,
  nativeRangeLayer,
  occurrenceLayer,
  projectionLayers,
  referenceLayer,
} from './layers'
import { OccurrenceLegend, RasterLegend } from './Legend'
import { projectionView, resolveProjection } from './projection'
import { ProjectionControls } from './ProjectionControls'
import { TimeSlider } from './TimeSlider'

interface Props {
  layers: LayerSet
  nativeRange: NativeRangeOut | null | undefined
  timeline: Timeline | undefined
}

function occurrenceTooltip(info: PickingInfo): string | null {
  const p = (info.object as { properties?: Record<string, unknown> } | undefined)?.properties
  if (!p) return null
  if (info.layer?.id?.startsWith('reference-records')) {
    if (p.record_id !== undefined) {
      const status = Number(p.n_absent) > 0 ? 'reported absent' : 'present'
      return `Independent record #${p.record_id}
${status} · ${p.dataset_id}
(evaluation only)`
    }
    return `${p.n} independent records
${p.n_present ?? 0} present · ${p.n_absent ?? 0} absent`
  }
  if (p.record_id !== undefined) {
    return `${p.source} #${p.record_id}\n${p.range_label}${p.year ? ` · ${p.year}` : ''}`
  }
  return `${p.n} records\n${p.n_native ?? 0} native · ${p.n_introduced ?? 0} introduced`
}

export function DualMapView({ layers, nativeRange, timeline }: Props) {
  const viewState = useSelector(mapStore, (s) => s.viewState)
  const projection = useSelector(mapStore, (s) => s.projection)
  const messOverlay = useSelector(mapStore, (s) => s.messOverlay)
  const overlaySource = useSelector(mapStore, (s) => s.overlaySource)
  const maxYear = useSelector(mapStore, (s) => s.maxYear)
  const showNative = useSelector(mapStore, (s) => s.showNativeRange)
  const hiresOverlay = useSelector(mapStore, (s) => s.hiresOverlay)
  const showEffort = useSelector(mapStore, (s) => s.showEffort)
  const showReference = useSelector(mapStore, (s) => s.showReference)

  // Separate instances per map — deck.gl layers cannot be shared between Deck instances.
  const makeNative = useMemo(
    () => (id: string) =>
      nativeRange
        ? [
            nativeRangeLayer({
              id,
              geometry: nativeRange.geometry as GeoJSON.MultiPolygon,
              status: nativeRange.status,
              visible: showNative,
            }),
          ]
        : [],
    [nativeRange, showNative],
  )

  const leftLayers = useMemo(
    () => [
      ...(layers.effort && showEffort ? [effortLayer({ layer: layers.effort })] : []),
      ...makeNative('native-range-left'),
      occurrenceLayer({ layer: layers.occurrences, maxYear }),
      ...(layers.reference && showReference ? [referenceLayer({ layer: layers.reference })] : []),
    ],
    [layers.occurrences, layers.effort, layers.reference, maxYear, makeNative, showEffort, showReference],
  )

  const { base, extrapolation } = resolveProjection(layers, projection, overlaySource)
  const view = projectionView(projection)
  const isScenario = projection.startsWith('scenario:')
  // The high-resolution region refines current-climate suitability only.
  const hires = projection === 'suitability' ? layers.hires : null
  const rightLayers = useMemo(
    () => [
      ...(isBamLayer(projection)
        ? bamLayers({ id: projection, base, extrapolation }, messOverlay)
        : projectionLayers({ base, extrapolation }, messOverlay)),
      ...(hiresOverlay ? hiresLayers(hires, messOverlay, overlaySource) : []),
      ...makeNative('native-range-right'),
    ],
    [projection, base, extrapolation, messOverlay, overlaySource, hires, hiresOverlay, makeNative],
  )

  const hasModel = !!layers.suitability
  const caveats = layers.caveats

  return (
    // Controls sit above the maps, not on them. The two panels share their rows (subgrid), so
    // both maps start and end at the same height however far the controls wrap.
    <div className="grid grid-cols-1 gap-3 lg:h-[640px] lg:grid-cols-2 lg:grid-rows-[auto_minmax(0,1fr)]">
      {/* ---------------- Left: observed occurrences ---------------- */}
      <section aria-label="Observed occurrences" className="grid min-w-0 grid-rows-[auto_420px] overflow-hidden rounded-xl border bg-card lg:row-span-2 lg:grid-rows-subgrid lg:gap-y-0">
        <div className="space-y-2 border-b px-3 py-2">
          <div className="flex min-h-8 flex-wrap items-center gap-x-3 gap-y-2">
            <h2 className="mr-auto flex items-center gap-1.5 text-xs font-semibold">
              <MapIcon className="size-3.5" /> Observed occurrences
            </h2>
            {nativeRange && (
              <label className="flex items-center gap-2 text-xs whitespace-nowrap">
                <Switch
                  checked={showNative}
                  onCheckedChange={mapActions.setShowNativeRange}
                  aria-label="Show native range"
                />
                Native range
                {nativeRange.status === 'draft' && (
                  <span className="text-warning">(draft)</span>
                )}
              </label>
            )}
            {layers.effort && (
              <Tooltip>
                <TooltipTrigger asChild>
                  <label className="flex items-center gap-2 text-xs whitespace-nowrap">
                    <Switch
                      checked={showEffort}
                      onCheckedChange={mapActions.setShowEffort}
                      aria-label="Show sampling effort"
                    />
                    Sampling effort
                  </label>
                </TooltipTrigger>
                <TooltipContent>{layers.effort.description}</TooltipContent>
              </Tooltip>
            )}
            {layers.reference && (
              <Tooltip>
                <TooltipTrigger asChild>
                  <label className="flex items-center gap-2 text-xs whitespace-nowrap">
                    <Switch
                      checked={showReference}
                      onCheckedChange={mapActions.setShowReference}
                      aria-label="Show independent records"
                    />
                    Independent records
                  </label>
                </TooltipTrigger>
                <TooltipContent>
                  Uploaded surveys and GBIF-reported absences. They evaluate the model and are
                  never used to train it.
                </TooltipContent>
              </Tooltip>
            )}
          </div>
          {timeline?.min_year != null && timeline.max_year != null && (
            <TimeSlider minYear={timeline.min_year} maxYear={timeline.max_year} />
          )}
        </div>
        <div className="relative">
        <DeckMap
          layers={leftLayers}
          viewState={viewState}
          onViewStateChange={mapActions.setViewState}
          getTooltip={occurrenceTooltip}
        >
          <div className="absolute bottom-3 left-3 flex flex-col gap-2">
            {layers.effort && showEffort && <RasterLegend layer={layers.effort} />}
            <OccurrenceLegend showReference={!!layers.reference && showReference} />
          </div>
        </DeckMap>
        </div>
      </section>

      {/* ---------------- Right: projection ---------------- */}
      <section aria-label="Model projection" className="grid min-w-0 grid-rows-[auto_420px] overflow-hidden rounded-xl border bg-card lg:row-span-2 lg:grid-rows-subgrid lg:gap-y-0">
        <div className="border-b px-3 py-2">
          {hasModel ? (
            <ProjectionControls layers={layers} />
          ) : (
            <h2 className="flex min-h-8 items-center gap-1.5 text-xs font-semibold">
              <Layers className="size-3.5" /> Model projection
            </h2>
          )}
        </div>
        <div className="relative">
        <DeckMap
          layers={rightLayers}
          viewState={viewState}
          onViewStateChange={mapActions.setViewState}
          onBoundsChange={mapActions.setViewBounds}
        >
          {hasModel ? (
            <>
              <div className="absolute bottom-3 left-3 flex flex-col gap-2">
                {base && (
                  <RasterLegend
                    layer={base}
                    showDescription={base.id !== 'mess' && !['suitability', 'zones'].includes(view) && !isScenario}
                  />
                )}
                {messOverlay && extrapolation && <RasterLegend layer={extrapolation} />}
                {isScenario && !extrapolation && (
                  <div className="max-w-56 rounded-lg border border-warning/40 bg-card/90 px-3 py-2 text-[11px] text-warning">
                    This scenario projection predates per-scenario MESS; re-project it to see
                    where it extrapolates.
                  </div>
                )}
              </div>
              {caveats && (
                <Tooltip>
                  <TooltipTrigger asChild>
                    <Badge
                      variant={caveats.confidence_label === 'lower' ? 'warning' : 'secondary'}
                      className="absolute top-3 right-3 cursor-help bg-card/85 backdrop-blur"
                    >
                      <AlertTriangle />
                      Model {caveats.model_type}
                      {caveats.confidence_label === 'lower' ? ' · lower confidence' : ''}
                    </Badge>
                  </TooltipTrigger>
                  <TooltipContent side="left">{caveats.transferability_caveat}</TooltipContent>
                </Tooltip>
              )}
              {caveats?.bam_explanation && (
                <Tooltip>
                  <TooltipTrigger asChild>
                    <Badge
                      variant="secondary"
                      className="absolute top-12 right-3 cursor-help bg-card/85 backdrop-blur"
                    >
                      <Info /> A ≠ A×M ≠ risk
                    </Badge>
                  </TooltipTrigger>
                  <TooltipContent side="left" className="max-w-80">
                    {caveats.bam_explanation}
                  </TooltipContent>
                </Tooltip>
              )}
            </>
          ) : (
            <div className="absolute inset-0 flex items-center justify-center bg-background/40 backdrop-blur-[1px]">
              <div className="max-w-xs rounded-lg border bg-card/90 p-4 text-center text-sm shadow">
                <p className="font-medium">No projection yet</p>
                <p className="mt-1 text-xs text-muted-foreground">
                  Suitability, range zones and the MESS uncertainty layer appear here once a
                  model has been trained on a confirmed native range.
                </p>
              </div>
            </div>
          )}
        </DeckMap>
        </div>
      </section>
    </div>
  )
}
