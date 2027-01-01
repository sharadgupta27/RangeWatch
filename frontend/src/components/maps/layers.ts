/**
 * Composable deck.gl layer-config functions (CLAUDE.md: never inline layers in pages), reused
 * by the dual-map view, the native-range editor and future bulletin previews.
 *
 * Occurrences arrive as pg_tileserv vector tiles that are already aggregated server-side at
 * low zoom (count per grid cell), so large point sets are never rendered unaggregated.
 */
import type { Layer } from '@deck.gl/core'
import { MVTLayer, TileLayer } from '@deck.gl/geo-layers'
import { BitmapLayer, GeoJsonLayer, ScatterplotLayer } from '@deck.gl/layers'
import type { Feature, MultiPolygon, Polygon } from 'geojson'

import type { HiresLayer, RasterLayer, VectorLayer } from '@/api/types'
import { isDiagnosticLayer, type OverlaySource } from '@/store/mapStore'

export type RGBA = [number, number, number, number]

export const COLORS = {
  native: [42, 157, 143, 230] as RGBA,
  introduced: [244, 132, 95, 235] as RGBA,
  unknown: [148, 163, 184, 210] as RGBA,
  nativeRangeFill: [42, 157, 143, 28] as RGBA,
  nativeRangeLine: [94, 234, 212, 255] as RGBA,
  nativeRangeSelectedFill: [251, 191, 36, 80] as RGBA,
  nativeRangeSelectedLine: [251, 191, 36, 255] as RGBA,
  referencePresent: [168, 85, 247, 235] as RGBA,
  referenceAbsent: [248, 250, 252, 235] as RGBA,
}

interface ReferenceProps {
  n?: number
  n_present?: number
  n_absent?: number
}

/** Independent records: violet for survey presences, white for reported absences (blended
 *  by the absent share in aggregated cells). */
export function referenceColor(p: ReferenceProps): RGBA {
  const n = Math.max(1, p.n ?? 1)
  const absent = Math.min(1, (p.n_absent ?? 0) / n)
  const a = COLORS.referencePresent
  const b = COLORS.referenceAbsent
  return [0, 1, 2, 3].map((i) => Math.round(a[i]! * (1 - absent) + b[i]! * absent)) as RGBA
}

/**
 * Evaluation-only records (uploaded surveys, GBIF absences) from pg_tileserv, aggregated
 * server-side below z7 like occurrences. A thicker dark outline sets them apart from the
 * occurrences underneath.
 */
export function referenceLayer(opts: { layer: VectorLayer; visible?: boolean }): Layer {
  return new MVTLayer<ReferenceProps>({
    id: 'reference-records',
    data: opts.layer.tile_url,
    visible: opts.visible ?? true,
    minZoom: 0,
    maxZoom: 14,
    pointType: 'circle',
    pointRadiusUnits: 'pixels',
    getPointRadius: (f: Feature) => occurrenceRadius((f.properties ?? {}) as ReferenceProps),
    getFillColor: (f: Feature) => referenceColor((f.properties ?? {}) as ReferenceProps),
    getLineColor: [15, 23, 42, 230],
    lineWidthUnits: 'pixels',
    getLineWidth: 1.5,
    stroked: true,
    pickable: true,
  })
}

/** Target-group sampling effort (titiler COG) drawn under the observed occurrences. */
export function effortLayer(opts: { layer: RasterLayer; visible?: boolean }): Layer {
  return rasterTileLayer({ id: 'sampling-effort', opacity: 0.7, ...opts })
}

/** Occurrence tile URL with the time-slider bound appended as a pg_tileserv function arg. */
export function occurrenceTileUrl(layer: VectorLayer, maxYear: number | null): string {
  return maxYear === null ? layer.tile_url : `${layer.tile_url}&max_year=${maxYear}`
}

export interface OccurrenceProps {
  n?: number
  n_native?: number
  n_introduced?: number
  range_label?: 'native' | 'introduced' | 'unknown'
}

/** Colour of an (aggregated) occurrence feature: blend by the introduced share. */
export function occurrenceColor(p: OccurrenceProps): RGBA {
  if (p.range_label) return COLORS[p.range_label]
  const n = p.n ?? 1
  const share = n > 0 ? (p.n_introduced ?? 0) / n : 0
  const nativeShare = n > 0 ? (p.n_native ?? 0) / n : 0
  if (share === 0 && nativeShare === 0) return COLORS.unknown
  const mix = share / Math.max(share + nativeShare, 1e-9)
  const a = COLORS.native
  const b = COLORS.introduced
  return [0, 1, 2, 3].map((i) => Math.round(a[i]! * (1 - mix) + b[i]! * mix)) as RGBA
}

/** Pixel radius: sqrt-scaled by the aggregated count so dense cells read as larger. */
export function occurrenceRadius(p: OccurrenceProps): number {
  const n = Math.max(1, p.n ?? 1)
  return Math.min(18, 2.5 + Math.sqrt(n) * 1.1)
}

export function occurrenceLayer(opts: {
  layer: VectorLayer
  maxYear: number | null
  visible?: boolean
}): Layer {
  const url = occurrenceTileUrl(opts.layer, opts.maxYear)
  return new MVTLayer<OccurrenceProps>({
    id: 'occurrences',
    data: url,
    visible: opts.visible ?? true,
    minZoom: 0,
    maxZoom: 14,
    pointType: 'circle',
    pointRadiusUnits: 'pixels',
    getPointRadius: (f: Feature) => occurrenceRadius((f.properties ?? {}) as OccurrenceProps),
    getFillColor: (f: Feature) => occurrenceColor((f.properties ?? {}) as OccurrenceProps),
    getLineColor: [15, 23, 42, 160],
    lineWidthUnits: 'pixels',
    getLineWidth: 0.5,
    stroked: true,
    pickable: true,
    updateTriggers: { getFillColor: url, getPointRadius: url },
  })
}

/** Raster XYZ tiles from titiler rendered through a BitmapLayer. */
export function rasterTileLayer(opts: {
  id: string
  layer: RasterLayer
  opacity?: number
  visible?: boolean
  /** Only request tiles inside [west, south, east, north] (regional rasters). */
  extent?: [number, number, number, number]
}): Layer {
  return new TileLayer({
    id: opts.id,
    data: opts.layer.tile_url,
    visible: opts.visible ?? true,
    opacity: opts.opacity ?? 0.85,
    ...(opts.extent ? { extent: opts.extent } : {}),
    minZoom: 0,
    maxZoom: 10,
    tileSize: 256,
    maxRequests: 12,
    renderSubLayers: (props) => {
      const [[west, south], [east, north]] = props.tile.boundingBox as [
        [number, number],
        [number, number],
      ]
      return new BitmapLayer({
        ...props,
        id: `${props.id}-bitmap`,
        data: undefined,
        image: props.data,
        bounds: [west, south, east, north],
      })
    },
  })
}

export function nativeRangeLayer(opts: {
  geometry: Polygon | MultiPolygon
  status: 'draft' | 'confirmed'
  visible?: boolean
  /** Unique per map: a layer instance cannot be shared between Deck instances. */
  id?: string
}): Layer {
  return new GeoJsonLayer({
    id: opts.id ?? 'native-range',
    data: { type: 'Feature', geometry: opts.geometry, properties: {} } as Feature,
    visible: opts.visible ?? true,
    stroked: true,
    filled: true,
    getFillColor: COLORS.nativeRangeFill,
    getLineColor: COLORS.nativeRangeLine,
    getLineWidth: 2,
    lineWidthUnits: 'pixels',
    // Dashed look for unconfirmed drafts is conveyed via reduced opacity.
    opacity: opts.status === 'confirmed' ? 1 : 0.6,
  })
}

export const HIRES_OUTLINE: RGBA = [250, 204, 21, 230]

/**
 * Regional high-resolution suitability drawn over the global current-climate layer, with
 * that region's own extrapolation overlay (MESS mask, or the diagnostic consensus when chosen
 * and available) and an outline of the region.
 */
export function hiresLayers(
  hires: HiresLayer | null | undefined,
  messOverlay: boolean,
  overlaySource: OverlaySource = 'mess',
): Layer[] {
  if (!hires) return []
  const [west, south, east, north] = hires.bbox as [number, number, number, number]
  const extent: [number, number, number, number] = [west, south, east, north]
  const out: Layer[] = [
    rasterTileLayer({ id: 'hires-suitability', layer: hires.suitability, extent, opacity: 0.95 }),
  ]
  if (messOverlay) {
    const overlay = (overlaySource === 'consensus' && hires.consensus) || hires.extrapolation
    out.push(rasterTileLayer({ id: 'hires-extrapolation', layer: overlay, extent, opacity: 0.75 }))
  }
  out.push(
    new GeoJsonLayer({
      id: 'hires-outline',
      data: {
        type: 'Feature',
        properties: {},
        geometry: {
          type: 'Polygon',
          coordinates: [[[west, south], [east, south], [east, north], [west, north], [west, south]]],
        },
      } as Feature,
      stroked: true,
      filled: false,
      getLineColor: HIRES_OUTLINE,
      getLineWidth: 1.5,
      lineWidthUnits: 'pixels',
    }),
  )
  return out
}

export interface ProjectionLayerConfig {
  base: RasterLayer | null
  extrapolation: RasterLayer | null
}

/**
 * The projection stack for the right-hand map: the chosen projection plus — whenever that
 * projection is a suitability/zones view — the extrapolation overlay when enabled. Diagnostic
 * views (MESS, exDet, MOP, Shape, AOA, consensus) are the uncertainty itself: no overlay.
 */
export function projectionLayers(cfg: ProjectionLayerConfig, messOverlay: boolean): Layer[] {
  const out: Layer[] = []
  if (cfg.base) out.push(rasterTileLayer({ id: `projection-${cfg.base.id}`, layer: cfg.base }))
  const showsSuitability = cfg.base !== null && !isDiagnosticLayer(cfg.base.id)
  if (cfg.extrapolation && messOverlay && showsSuitability) {
    out.push(
      rasterTileLayer({ id: 'extrapolation-overlay', layer: cfg.extrapolation, opacity: 0.75 }),
    )
  }
  return out
}

// --------------------------------------------------------------------------- record locator
/** Zoom used when a record has no coordinate uncertainty: streets and fields are visible. */
export const LOCATE_DEFAULT_ZOOM = 11
const LOCATE_MIN_ZOOM = 4
const LOCATE_MAX_ZOOM = 14
/** On-screen radius (px) the uncertainty circle is fitted to. */
const LOCATE_RADIUS_PX = 70

/**
 * Zoom that frames one record: its coordinate-uncertainty circle spans about
 * LOCATE_RADIUS_PX on screen (web-mercator metres per pixel at the record's latitude).
 */
export function locateZoom(latitude: number, uncertaintyM: number | null | undefined): number {
  if (uncertaintyM == null || !(uncertaintyM > 0)) return LOCATE_DEFAULT_ZOOM
  const metresPerPixelZ0 = 156543.03392 * Math.cos((latitude * Math.PI) / 180)
  const z = Math.log2((metresPerPixelZ0 * LOCATE_RADIUS_PX) / uncertaintyM)
  return Math.min(LOCATE_MAX_ZOOM, Math.max(LOCATE_MIN_ZOOM, z))
}

export const FOCUS_COLOR: RGBA = [250, 204, 21, 255]

/**
 * Highlight for the record being reviewed: its coordinate-uncertainty circle (true metres)
 * and a ring + dot drawn above the occurrence tiles, so it stands out among neighbours.
 */
export function focusLayers(opts: {
  longitude: number
  latitude: number
  uncertaintyM?: number | null
}): Layer[] {
  const point = [{ position: [opts.longitude, opts.latitude] as [number, number] }]
  const out: Layer[] = []
  if (opts.uncertaintyM != null && opts.uncertaintyM > 0) {
    out.push(
      new ScatterplotLayer({
        id: 'focus-uncertainty',
        data: point,
        getPosition: (d: (typeof point)[number]) => d.position,
        radiusUnits: 'meters',
        getRadius: opts.uncertaintyM,
        filled: true,
        getFillColor: [FOCUS_COLOR[0], FOCUS_COLOR[1], FOCUS_COLOR[2], 40],
        stroked: true,
        getLineColor: [FOCUS_COLOR[0], FOCUS_COLOR[1], FOCUS_COLOR[2], 200],
        lineWidthUnits: 'pixels',
        getLineWidth: 1.5,
        updateTriggers: { getRadius: opts.uncertaintyM },
      }),
    )
  }
  out.push(
    new ScatterplotLayer({
      id: 'focus-point',
      data: point,
      getPosition: (d: (typeof point)[number]) => d.position,
      radiusUnits: 'pixels',
      getRadius: 9,
      filled: true,
      getFillColor: [FOCUS_COLOR[0], FOCUS_COLOR[1], FOCUS_COLOR[2], 90],
      stroked: true,
      getLineColor: FOCUS_COLOR,
      lineWidthUnits: 'pixels',
      getLineWidth: 2.5,
    }),
  )
  return out
}

// --------------------------------------------------------------------------- BAM (A, M, A × M)
/**
 * Accessibility (the M of BAM: reachable from established populations, 0–1). It does not
 * depend on climate, so no extrapolation overlay belongs on top of it.
 */
export function accessibilityLayer(opts: { layer: RasterLayer; visible?: boolean }): Layer {
  return rasterTileLayer({ id: 'bam-accessibility', opacity: 0.8, ...opts })
}

/**
 * Establishment likelihood = climatic suitability (A) × accessibility (M). A separate product,
 * not invasion risk; the suitability extrapolation (MESS) overlay still applies to it.
 */
export function establishmentLayer(opts: { layer: RasterLayer; visible?: boolean }): Layer {
  return rasterTileLayer({ id: 'bam-establishment', opacity: 0.85, ...opts })
}

/**
 * The projection stack for a BAM view: the accessibility map alone, or the establishment map
 * with the current-climate extrapolation overlay when enabled (inherited from suitability).
 */
export function bamLayers(
  cfg: ProjectionLayerConfig & { id: 'accessibility' | 'establishment' },
  messOverlay: boolean,
): Layer[] {
  if (!cfg.base) return []
  if (cfg.id === 'accessibility') return [accessibilityLayer({ layer: cfg.base })]
  const out: Layer[] = [establishmentLayer({ layer: cfg.base })]
  if (cfg.extrapolation && messOverlay) {
    out.push(
      rasterTileLayer({ id: 'extrapolation-overlay', layer: cfg.extrapolation, opacity: 0.75 }),
    )
  }
  return out
}
