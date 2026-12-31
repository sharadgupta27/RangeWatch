import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { Tabs } from '@/components/ui/tabs'

import { WorkspaceNav } from './WorkspaceNav'
import { TAB_IDS, tabGroup } from './workspaceTabs'

describe('workspace navigation', () => {
  it('keeps every page id that existing ?tab= links use', () => {
    for (const id of [
      'overview', 'card', 'model', 'monitoring', 'native-range',
      'severity', 'lineage', 'occurrences', 'quality', 'independent',
    ])
      expect(TAB_IDS).toContain(id)
    expect(new Set(TAB_IDS).size).toBe(TAB_IDS.length)
  })

  it('shows the pages of the open group and opens the first page of another', () => {
    const onChange = vi.fn()
    render(
      <Tabs value="severity">
        <WorkspaceNav tab="severity" onChange={onChange} />
      </Tabs>,
    )
    expect(tabGroup('severity').id).toBe('setup')
    expect(screen.getAllByRole('tab').map((t) => t.textContent)).toEqual([
      'Native range', 'Climate & region', 'Severity settings',
    ])
    fireEvent.click(screen.getByRole('button', { name: 'Data' }))
    expect(onChange).toHaveBeenCalledWith('occurrences')
  })
})
