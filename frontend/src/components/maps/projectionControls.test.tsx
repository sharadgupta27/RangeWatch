import { fireEvent, render, screen } from '@testing-library/react'
import { beforeEach, describe, expect, it } from 'vitest'

import type { LayerSet, RasterLayer, ScenarioLayer } from '@/api/types'
import { TooltipProvider } from '@/components/ui/tooltip'
import { mapActions, mapStore } from '@/store/mapStore'

import { projectionView, scenarioMaps, switchScenario } from './projection'
import { ProjectionControls } from './ProjectionControls'

const raster = (id: string) =>
  ({ id, label: id, kind: 'continuous', tile_url: '', legend: [], description: id }) as RasterLayer
const scenario = (name: string, ensemble = false) =>
  ({
    id: `scenario:${name}`,
    name,
    label: name,
    suitability: raster(name),
    extrapolation: raster(`mess-${name}`),
    change: raster(`change:${name}`),
    gcm_ensemble: ensemble ? { sd: raster(`gcm-sd:${name}`) } : null,
  }) as unknown as ScenarioLayer

const single = scenario('a_ssp245_2050')
const ensemble = scenario('ensemble_ssp245_2050', true)
const layers = {
  suitability: raster('suitability'),
  zones: raster('zones'),
  mess: raster('mess'),
  extrapolation: raster('extrapolation'),
  products: [raster('binary:p10')],
  scenarios: [single, ensemble],
} as unknown as LayerSet

const show = (l: LayerSet) =>
  render(
    <TooltipProvider>
      <ProjectionControls layers={l} />
    </TooltipProvider>,
  )

describe('projection controls', () => {
  beforeEach(() => mapActions.resetForSpecies())

  it('groups every kind of projection under one view', () => {
    expect(projectionView('suitability')).toBe('suitability')
    expect(projectionView('aoa')).toBe('extrapolation')
    expect(projectionView('product:binary:p10')).toBe('more')
    for (const id of ['scenario:x', 'product:change:x', 'product:gcm-sd:x', 'product:varpart:gcm'])
      expect(projectionView(id as `scenario:${string}`)).toBe('future')
  })

  it('keeps the kind of map when the scenario changes, if it exists there', () => {
    expect(scenarioMaps(ensemble).map((m) => m.kind)).toEqual(['suitability', 'change', 'sd'])
    expect(switchScenario('product:change:a_ssp245_2050', single, ensemble)).toBe(
      'product:change:ensemble_ssp245_2050',
    )
    expect(switchScenario('product:gcm-sd:ensemble_ssp245_2050', ensemble, single)).toBe(single.id)
  })

  it('shows a picker only in the view it belongs to and keeps the MESS overlay reachable', () => {
    show(layers)
    expect(screen.queryByLabelText('Climate scenario')).toBeNull()
    expect(screen.getByLabelText('Extrapolation overlay')).toBeChecked()
    fireEvent.click(screen.getByRole('radio', { name: 'Future climate' }))
    expect(mapStore.state.projection).toBe(ensemble.id)
    expect(screen.getByLabelText('Climate scenario')).toBeInTheDocument()
    expect(screen.getByLabelText('Scenario map')).toBeInTheDocument()
    expect(screen.getByLabelText('Extrapolation overlay')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('radio', { name: 'More maps' }))
    expect(mapStore.state.projection).toBe('product:binary:p10')
    expect(screen.queryByLabelText('Climate scenario')).toBeNull()
  })

  it('offers no future or product view when the model has none', () => {
    show({ ...layers, scenarios: [], products: [] })
    expect(screen.queryByRole('radio', { name: 'Future climate' })).toBeNull()
    expect(screen.queryByRole('radio', { name: 'More maps' })).toBeNull()
  })
})
