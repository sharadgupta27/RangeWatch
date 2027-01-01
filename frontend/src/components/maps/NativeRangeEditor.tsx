import {
  DrawPolygonMode,
  EditableGeoJsonLayer,
  ModifyMode,
  TranslateMode,
  ViewMode,
} from '@deck.gl-community/editable-layers'
import { useSelector } from '@tanstack/react-store'
import type { FeatureCollection, MultiPolygon, Polygon, Position } from 'geojson'
import {
  CheckCircle2,
  MousePointer2,
  Move,
  PenLine,
  PlusSquare,
  RotateCcw,
  Save,
  Trash2,
} from 'lucide-react'
import { useCallback, useEffect, useMemo, useState } from 'react'

import type { NativeRangeOut, VectorLayer } from '@/api/types'
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group'
import { formatDate } from '@/lib/utils'
import { mapActions, mapStore } from '@/store/mapStore'

import { DeckMap } from './DeckMap'
import { COLORS, occurrenceLayer } from './layers'

type EditMode = 'select' | 'modify' | 'translate' | 'draw'
const MODES = {
  select: ViewMode,
  modify: ModifyMode,
  translate: TranslateMode,
  draw: DrawPolygonMode,
} as const

/** Split a (Multi)Polygon into one editable Polygon feature per part. */
export function toFeatureCollection(geom: Polygon | MultiPolygon): FeatureCollection<Polygon> {
  const parts: Position[][][] = geom.type === 'Polygon' ? [geom.coordinates] : geom.coordinates
  return {
    type: 'FeatureCollection',
    features: parts.map((coordinates) => ({
      type: 'Feature',
      properties: {},
      geometry: { type: 'Polygon', coordinates },
    })),
  }
}

/** Merge all edited polygon features back into a single MultiPolygon for the API. */
export function toMultiPolygon(fc: FeatureCollection): MultiPolygon | null {
  const coords: Position[][][] = []
  for (const f of fc.features) {
    if (f.geometry?.type === 'Polygon') coords.push(f.geometry.coordinates)
    if (f.geometry?.type === 'MultiPolygon') coords.push(...f.geometry.coordinates)
  }
  return coords.length ? { type: 'MultiPolygon', coordinates: coords } : null
}

/** Selection after clicking a part: a plain click replaces it, an additive one toggles the part. */
export function nextSelection(selected: number[], index: number, additive: boolean): number[] {
  if (!additive) return [index]
  return selected.includes(index) ? selected.filter((i) => i !== index) : [...selected, index]
}

/** Preselect only when unambiguous: with several parts, the first may well be off-screen. */
const initialSelection = (fc: FeatureCollection) => (fc.features.length === 1 ? [0] : [])

function editorHint(mode: EditMode, parts: number, selected: number): string | null {
  if (mode === 'draw') return 'Click to add vertices, double-click to close the polygon.'
  if (parts === 0) return 'No polygons left. Use Add area to draw one, or Revert.'
  if (mode === 'select') {
    return selected === 0
      ? 'Click a polygon to select it. Shift-click selects several.'
      : `${selected} of ${parts} selected. Press Delete to remove, Esc to clear.`
  }
  if (selected > 0) return null
  return mode === 'modify'
    ? 'Click a polygon to edit its vertices.'
    : 'Click a polygon, then drag to move it.'
}

interface Props {
  nativeRange: NativeRangeOut
  occurrences: VectorLayer
  saving: boolean
  onSave: (geometry: MultiPolygon, confirm: boolean) => void
}

export function NativeRangeEditor({ nativeRange, occurrences, saving, onSave }: Props) {
  const viewState = useSelector(mapStore, (s) => s.viewState)
  const serverFc = useMemo(
    () => toFeatureCollection(nativeRange.geometry as MultiPolygon),
    [nativeRange.geometry],
  )
  const [fc, setFc] = useState<FeatureCollection>(serverFc)
  const [mode, setMode] = useState<EditMode>('modify')
  const [selected, setSelected] = useState<number[]>(() => initialSelection(serverFc))
  const reset = useCallback(() => {
    setFc(serverFc)
    setSelected(initialSelection(serverFc))
  }, [serverFc])
  useEffect(reset, [reset])

  const deleteSelected = useCallback(() => {
    if (selected.length === 0) return
    setFc((prev) => ({ ...prev, features: prev.features.filter((_, i) => !selected.includes(i)) }))
    // Indexes shift after a delete; never leave another part silently selected.
    setSelected([])
  }, [selected])

  const changeMode = (next: EditMode) => {
    setMode(next)
    // Vertices can only be inserted while a single part is selected.
    if (next === 'modify') setSelected((prev) => prev.slice(-1))
  }

  useEffect(() => {
    if (mode !== 'select') return
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null
      if (target?.closest?.('input, textarea, select, [contenteditable="true"], [role="dialog"]')) return
      if (e.key === 'Delete' || e.key === 'Backspace') {
        e.preventDefault()
        deleteSelected()
      } else if (e.key === 'Escape') {
        setSelected([])
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [mode, deleteSelected])

  const dirty = JSON.stringify(fc) !== JSON.stringify(serverFc)
  const geometry = toMultiPolygon(fc)
  const hint = editorHint(mode, fc.features.length, selected.length)

  const editLayer = useMemo(
    () =>
      new EditableGeoJsonLayer({
        id: 'native-range-editor',
        data: fc as FeatureCollection,
        mode: MODES[mode],
        selectedFeatureIndexes: mode === 'draw' ? [] : selected,
        onEdit: ({ updatedData, editType }) => {
          setFc(updatedData as FeatureCollection)
          if (editType === 'addFeature') {
            setSelected([(updatedData as FeatureCollection).features.length - 1])
            setMode('modify')
          }
        },
        onClick: (
          info: { index: number; isGuide?: boolean },
          event?: { srcEvent?: { shiftKey?: boolean } },
        ) => {
          // Guides are vertex handles: their index is a handle index, not a polygon part.
          if (mode === 'draw' || info.isGuide || info.index < 0) return
          const additive = mode === 'select' && Boolean(event?.srcEvent?.shiftKey)
          setSelected((prev) => nextSelection(prev, info.index, additive))
        },
        pickable: true,
        getFillColor: (_f: unknown, isSelected?: boolean) =>
          isSelected ? COLORS.nativeRangeSelectedFill : COLORS.nativeRangeFill,
        getLineColor: (_f: unknown, isSelected?: boolean) =>
          isSelected ? COLORS.nativeRangeSelectedLine : COLORS.nativeRangeLine,
        getLineWidth: 2,
        lineWidthUnits: 'pixels',
        getEditHandlePointColor: [250, 250, 250, 255],
        getEditHandlePointRadius: 4,
        editHandlePointRadiusUnits: 'pixels',
      }),
    [fc, mode, selected],
  )

  const layers = useMemo(
    () => [occurrenceLayer({ layer: occurrences, maxYear: null }), editLayer],
    [occurrences, editLayer],
  )

  return (
    <div className="grid gap-4 xl:grid-cols-[1fr_320px]">
      <div className="relative h-[560px] overflow-hidden rounded-xl border">
        <DeckMap
          layers={layers}
          viewState={viewState}
          onViewStateChange={mapActions.setViewState}
          doubleClickZoom={false}
          getCursor={({ isDragging }) => {
            if (mode === 'draw') return 'crosshair'
            if (isDragging) return 'grabbing'
            return mode === 'select' ? 'pointer' : 'grab'
          }}
        >
          <div className="absolute top-3 left-3 flex items-center gap-2">
            <ToggleGroup
              type="single"
              value={mode}
              onValueChange={(v) => v && changeMode(v as EditMode)}
            >
              <ToggleGroupItem value="select" aria-label="Select polygons">
                <MousePointer2 /> Select
              </ToggleGroupItem>
              <ToggleGroupItem value="modify" aria-label="Edit vertices">
                <PenLine /> Edit vertices
              </ToggleGroupItem>
              <ToggleGroupItem value="translate" aria-label="Move polygon">
                <Move /> Move
              </ToggleGroupItem>
              <ToggleGroupItem value="draw" aria-label="Draw additional area">
                <PlusSquare /> Add area
              </ToggleGroupItem>
            </ToggleGroup>
            {mode === 'select' && selected.length > 0 && (
              <Button variant="destructive" size="sm" onClick={deleteSelected}>
                <Trash2 /> Delete
              </Button>
            )}
          </div>
          {hint && (
            <div className="absolute top-14 left-3 rounded-md border bg-card/90 px-3 py-1.5 text-xs shadow backdrop-blur">
              {hint}
            </div>
          )}
        </DeckMap>
      </div>

      <div className="flex flex-col gap-4">
        <Alert variant={nativeRange.status === 'confirmed' ? 'info' : 'warning'}>
          <CheckCircle2 />
          <AlertTitle>
            {nativeRange.status === 'confirmed' ? 'Confirmed native range' : 'Review required'}
          </AlertTitle>
          <AlertDescription>
            The native range decides which records count as native vs. introduced, and therefore
            whether Model B (native + invaded) or Model A (native only) is trained. It is never
            finalised automatically — review it against GISD / POWO / literature and edit as needed
            before confirming.
          </AlertDescription>
        </Alert>

        <div className="space-y-2 rounded-xl border p-4 text-xs">
          <div className="flex items-center justify-between">
            <span className="text-muted-foreground">Status</span>
            <Badge variant={nativeRange.status === 'confirmed' ? 'success' : 'warning'}>
              {nativeRange.status}
            </Badge>
          </div>
          <div className="flex items-center justify-between gap-3">
            <span className="text-muted-foreground">Source</span>
            <span className="truncate font-mono text-[11px]">{nativeRange.source}</span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-muted-foreground">Last updated</span>
            <span>{formatDate(nativeRange.updated_ts, true)}</span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-muted-foreground">Polygon parts</span>
            <span>{fc.features.length}</span>
          </div>
          {nativeRange.note && (
            <p className="border-t pt-2 leading-relaxed text-muted-foreground">{nativeRange.note}</p>
          )}
        </div>

        <div className="grid grid-cols-2 gap-2">
          <Button variant="outline" size="sm" disabled={!dirty} onClick={reset}>
            <RotateCcw /> Revert
          </Button>
          <Button
            variant="outline"
            size="sm"
            disabled={mode === 'draw' || selected.length === 0}
            onClick={deleteSelected}
          >
            <Trash2 /> Delete selected
          </Button>
          <Button
            variant="secondary"
            size="sm"
            disabled={!geometry || saving}
            onClick={() => geometry && onSave(geometry, false)}
          >
            <Save /> Save draft
          </Button>
          <Button size="sm" disabled={!geometry || saving} onClick={() => geometry && onSave(geometry, true)}>
            <CheckCircle2 /> Confirm &amp; train
          </Button>
        </div>
        <p className="text-[11px] leading-relaxed text-muted-foreground">
          Confirming queues a pipeline run. If a model already exists, editing a confirmed range
          flags it for retraining.
        </p>
      </div>
    </div>
  )
}
