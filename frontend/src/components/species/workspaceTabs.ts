/**
 * Sections of the species workspace: five groups, each with its own pages. The page id is what
 * `?tab=` carries, so links stay valid when a page moves to another group.
 */
export const WORKSPACE_TABS = [
  {
    id: 'results',
    label: 'Results',
    pages: [
      { id: 'overview', label: 'Overview' },
      { id: 'projections', label: 'Climate futures & detail' },
      { id: 'card', label: 'Report & downloads' },
    ],
  },
  {
    id: 'model',
    label: 'Model',
    pages: [
      { id: 'model', label: 'Model insights' },
      { id: 'sensitivity', label: 'Sensitivity studies' },
      { id: 'lineage', label: 'Model lineage' },
    ],
  },
  {
    id: 'data',
    label: 'Data',
    pages: [
      { id: 'occurrences', label: 'Occurrences' },
      { id: 'quality', label: 'Data quality' },
      { id: 'independent', label: 'Independent data' },
    ],
  },
  { id: 'alerts', label: 'Monitoring', pages: [{ id: 'monitoring', label: 'Alerts' }] },
  {
    id: 'setup',
    label: 'Setup',
    pages: [
      { id: 'native-range', label: 'Native range' },
      { id: 'climate', label: 'Climate & region' },
      { id: 'severity', label: 'Severity settings' },
    ],
  },
] as const

export type TabGroup = (typeof WORKSPACE_TABS)[number]
export type TabGroupId = TabGroup['id']
export type Tab = TabGroup['pages'][number]['id']

export const TAB_IDS = WORKSPACE_TABS.flatMap((g) => g.pages.map((p): Tab => p.id))

export function tabGroup(tab: Tab): TabGroup {
  return WORKSPACE_TABS.find((g) => g.pages.some((p) => p.id === tab)) ?? WORKSPACE_TABS[0]
}
