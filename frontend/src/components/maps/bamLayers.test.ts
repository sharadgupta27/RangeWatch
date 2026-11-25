import { describe, expect, it } from 'vitest'

import type { LayerSet, RasterLayer } from '@/api/types'
import { isBamLayer } from '@/store/mapStore'

import { resolveProjection } from './DualMapView'
import { accessibilityLayer, bamLayers, establishmentLayer } from './layers'

const raster = (id: string): RasterLayer => ({
  id,
  label: id,
  kind: 'continuous',
  tile_url: `http://titiler/cog/tiles/{z}/{x}/{y}.png?url=${id}.tif`,
  legend: [],
  description: id,
})

const layers = {
  suitability: raster('suitability'),
  zones: raster('zones'),
  mess: raster('mess'),
  extrapolation: raster('extrapolation'),
  accessibility: raster('accessibility'),
  establishment: raster('establishment'),
} as unknown as LayerSet

describe('BAM layers (A, M, A × M)', () => {
  it('builds composable accessibility and establishment layer configs', () => {
    const acc = accessibilityLayer({ layer: raster('accessibility'), visible: false })
    expect(acc.id).toBe('bam-accessibility')
    expect(acc.props.visible).toBe(false)
    expect(acc.props.data).toBe(raster('accessibility').tile_url)
    expect(establishmentLayer({ layer: raster('establishment') }).id).toBe('bam-establishment')
  })

  it('shows accessibility without an extrapolation overlay (climate-independent)', () => {
    const r = resolveProjection(layers, 'accessibility')
    expect([r.base?.id, r.extrapolation]).toEqual(['accessibility', null])
    expect(bamLayers({ id: 'accessibility', ...r }, true).map((l) => l.id)).toEqual([
      'bam-accessibility',
    ])
  })

  it('keeps the MESS overlay on the establishment map, toggleable', () => {
    const r = resolveProjection(layers, 'establishment')
    expect([r.base?.id, r.extrapolation?.id]).toEqual(['establishment', 'extrapolation'])
    expect(bamLayers({ id: 'establishment', ...r }, true).map((l) => l.id)).toEqual([
      'bam-establishment',
      'extrapolation-overlay',
    ])
    expect(bamLayers({ id: 'establishment', ...r }, false).map((l) => l.id)).toEqual([
      'bam-establishment',
    ])
  })

  it('renders nothing for versions trained before the layers existed', () => {
    const old = { ...layers, accessibility: null, establishment: null } as unknown as LayerSet
    const r = resolveProjection(old, 'establishment')
    expect(bamLayers({ id: 'establishment', ...r }, true)).toEqual([])
    expect(isBamLayer('accessibility') && isBamLayer('establishment')).toBe(true)
    expect(isBamLayer('suitability')).toBe(false)
  })
})
