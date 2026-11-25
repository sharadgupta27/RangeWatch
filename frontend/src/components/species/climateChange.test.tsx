import { render, screen, within } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import type { LayerSet, RangeChangeOut, RasterLayer } from '@/api/types'
import { productLayers, resolveProjection } from '@/components/maps/DualMapView'

import { ClimateChangeSummary, rangeChangeRows, variancePartitionText } from './ClimateChangeSummary'

const raster = (id: string): RasterLayer => ({
  id,
  label: id,
  kind: 'categorical',
  tile_url: `http://tiles/${id}/{z}/{x}/{y}.png`,
  legend: [],
  description: id,
})

const rc = (over: Partial<RangeChangeOut> = {}): RangeChangeOut => ({
  threshold: 0.3,
  present_suitable_km2: 1000,
  future_suitable_km2: 1100,
  gain_km2: 300,
  loss_km2: 200,
  stable_km2: 800,
  net_change_km2: 100,
  gain_pct: 30,
  loss_pct: 20,
  net_change_pct: 10,
  centroid_shift_km: 152.4,
  centroid_bearing_deg: 5,
  centroid_bearing_label: 'N',
  elevation_shift_m: 85,
  elevation_status: 'available',
  method: 'm',
  ...over,
})

const ENS = 'ensemble_ssp245_2041-2060'
const layers = {
  suitability: raster('suitability'),
  extrapolation: raster('extrapolation'),
  products: [],
  caveats: {
    model_type: 'B',
    confidence_label: 'standard',
    transferability_caveat: 'Native-range models transfer only moderately.',
  },
  scenarios: [
    {
      id: `scenario:${ENS}`,
      name: ENS,
      label: 'GCM ensemble ssp245 2041-2060 (2 GCMs)',
      suitability: raster('suit-ens'),
      extrapolation: raster('extra-ens'),
      extrapolated_land_fraction: 0.12,
      range_change: rc(),
      gcm_ensemble: {
        ssp: 'ssp245',
        period: '2041-2060',
        n_gcms: 2,
        agreement: raster(`gcm-agreement:${ENS}`),
        sd: raster(`gcm-sd:${ENS}`),
      },
    },
    // a member of the ensemble: summarised by it
    {
      id: 'scenario:GCMA_ssp245_2041-2060',
      name: 'GCMA_ssp245_2041-2060',
      label: 'GCMA',
      suitability: raster('a'),
      extrapolation: raster('extra-a'),
      range_change: rc(),
    },
    // a lone GCM for another SSP: its own row
    {
      id: 'scenario:GCMA_ssp585_2041-2060',
      name: 'GCMA_ssp585_2041-2060',
      label: 'GCMA 585',
      suitability: raster('b'),
      extrapolation: raster('extra-b'),
      range_change: rc({ elevation_shift_m: null, elevation_status: 'unavailable', elevation_reason: 'no elevation layer' }),
    },
  ],
  variance_partition: [
    {
      period: '2041-2060',
      status: 'available',
      levels: { gcm: ['GCMA', 'GCMB'], ssp: ['ssp245', 'ssp585'] },
      fractions: { gcm: 0.25, ssp: 0.6, residual: 0.15 },
      layers: [raster('varpart:2041-2060:gcm'), raster('varpart:2041-2060:ssp')],
      extrapolation: raster('extrapolation:varpart_2041-2060'),
      model_component: { status: 'unavailable', reason: 'not projected per member' },
    },
  ],
} as unknown as LayerSet

describe('GCM ensemble outputs', () => {
  it('offers the spread and variance-partition maps with their own extrapolation masks', () => {
    const ids = productLayers(layers).map((l) => l.id)
    expect(ids).toEqual([
      `gcm-agreement:${ENS}`,
      `gcm-sd:${ENS}`,
      'varpart:2041-2060:gcm',
      'varpart:2041-2060:ssp',
    ])
    const sd = resolveProjection(layers, `product:gcm-sd:${ENS}`)
    expect([sd.base?.id, sd.extrapolation?.id]).toEqual([`gcm-sd:${ENS}`, 'extra-ens'])
    const vp = resolveProjection(layers, 'product:varpart:2041-2060:ssp')
    expect([vp.base?.id, vp.extrapolation?.id]).toEqual([
      'varpart:2041-2060:ssp',
      'extrapolation:varpart_2041-2060',
    ])
  })

  it('makes one range-change row per SSP × period', () => {
    expect(rangeChangeRows(layers).map((r) => [r.ssp, r.projection])).toEqual([
      ['ssp245', '2-GCM ensemble'],
      ['ssp585', 'GCMA'],
    ])
    expect(variancePartitionText(layers.variance_partition![0]!)).toBe('GCM 25% · SSP 60% · GCM × SSP 15%')
  })

  it('renders the table, the partition and the caveat', () => {
    render(<ClimateChangeSummary layers={layers} />)
    const table = screen.getByRole('table', { name: 'Range change per SSP and period' })
    const rows = within(table).getAllByRole('row')
    expect(rows).toHaveLength(3)
    expect(within(rows[1]!).getByText('+30.0%')).toBeTruthy()
    expect(within(rows[1]!).getByText('−20.0%')).toBeTruthy()
    expect(within(rows[1]!).getByText('152 km N')).toBeTruthy()
    expect(within(rows[1]!).getByText('+85 m')).toBeTruthy()
    expect(within(rows[2]!).getByText('n/a')).toBeTruthy()
    expect(screen.getByRole('img', { name: /Variance partition 2041-2060/ })).toBeTruthy()
    expect(screen.getByText(/model democracy/)).toBeTruthy()
    expect(screen.getByText(/transfer only moderately/)).toBeTruthy()
  })
})
