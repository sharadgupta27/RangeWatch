import type { Layer } from '@deck.gl/core'
import { act, fireEvent, render, screen } from '@testing-library/react'
import type { MultiPolygon, Position } from 'geojson'
import type { ReactNode } from 'react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { NativeRangeOut, VectorLayer } from '@/api/types'

import { NativeRangeEditor, nextSelection } from './NativeRangeEditor'

let layers: Layer[] = []
vi.mock('./DeckMap', () => ({
  DeckMap: (props: { layers: Layer[]; children?: ReactNode }) => {
    layers = props.layers
    return <div>{props.children}</div>
  },
}))
vi.mock('./layers', async (original) => ({
  ...(await original<typeof import('./layers')>()),
  occurrenceLayer: () => null,
}))

const square = (x: number): Position[][] => [[[x, 0], [x + 1, 0], [x + 1, 1], [x, 0]]]
const nativeRange = {
  geometry: { type: 'MultiPolygon', coordinates: [square(0), square(10), square(20)] },
  status: 'draft',
  source: 'test',
  note: null,
  updated_ts: '2027-01-01T00:00:00Z',
} as unknown as NativeRangeOut

type EditorProps = {
  selectedFeatureIndexes: number[]
  onClick: (info: object, event?: object) => void
}
const editor = () =>
  layers.find((l) => l?.id === 'native-range-editor')!.props as unknown as EditorProps
const click = (index: number, opts: { shiftKey?: boolean; isGuide?: boolean } = {}) =>
  act(() =>
    editor().onClick({ index, isGuide: opts.isGuide }, { srcEvent: { shiftKey: opts.shiftKey } }),
  )

describe('NativeRangeEditor selection', () => {
  const onSave = vi.fn<(geometry: MultiPolygon, confirm: boolean) => void>()
  const savedStarts = () => {
    fireEvent.click(screen.getByRole('button', { name: /save draft/i }))
    return onSave.mock.lastCall![0].coordinates.map((p) => p[0]?.[0]?.[0])
  }
  beforeEach(() => {
    onSave.mockClear()
    render(
      <NativeRangeEditor
        nativeRange={nativeRange}
        occurrences={{} as VectorLayer}
        saving={false}
        onSave={onSave}
      />,
    )
  })
  const selectMode = () => fireEvent.click(screen.getByRole('radio', { name: 'Select polygons' }))

  it('deletes only the clicked polygon and clears the selection', () => {
    expect(editor().selectedFeatureIndexes).toEqual([])
    selectMode()
    click(1)
    fireEvent.click(screen.getByRole('button', { name: 'Delete' }))
    expect(editor().selectedFeatureIndexes).toEqual([])
    expect(savedStarts()).toEqual([0, 20])
  })

  it('shift-click selects several, removed with the Delete key', () => {
    selectMode()
    click(0)
    click(2, { shiftKey: true })
    fireEvent.keyDown(window, { key: 'Delete' })
    expect(savedStarts()).toEqual([10])
  })

  it('ignores the Delete key outside select mode', () => {
    click(1)
    fireEvent.keyDown(window, { key: 'Delete' })
    expect(savedStarts()).toEqual([0, 10, 20])
  })

  it('does not change the selection when a vertex handle is clicked', () => {
    click(1)
    click(0, { isGuide: true })
    expect(editor().selectedFeatureIndexes).toEqual([1])
  })

  it('blocks saving an empty range and restores it on revert', () => {
    selectMode()
    click(0)
    click(1, { shiftKey: true })
    click(2, { shiftKey: true })
    fireEvent.keyDown(window, { key: 'Delete' })
    expect(screen.getByRole('button', { name: /confirm/i })).toBeDisabled()
    fireEvent.click(screen.getByRole('button', { name: /revert/i }))
    expect(savedStarts()).toEqual([0, 10, 20])
  })
})

it('nextSelection replaces or toggles', () => {
  expect(nextSelection([0], 2, false)).toEqual([2])
  expect(nextSelection([0], 2, true)).toEqual([0, 2])
  expect(nextSelection([0, 2], 2, true)).toEqual([0])
})
