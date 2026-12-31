import { BellRing, Gauge, ListTree, SlidersHorizontal, Sparkles } from 'lucide-react'

import { TabsList, TabsTrigger } from '@/components/ui/tabs'
import { cn } from '@/lib/utils'

import { tabGroup, WORKSPACE_TABS, type Tab, type TabGroupId } from './workspaceTabs'

const ICONS: Record<TabGroupId, typeof Gauge> = {
  results: Gauge,
  model: Sparkles,
  data: ListTree,
  alerts: BellRing,
  setup: SlidersHorizontal,
}

/** Two-level navigation: the groups, then the pages of the open group. Render inside `Tabs`. */
export function WorkspaceNav({ tab, onChange }: { tab: Tab; onChange: (t: Tab) => void }) {
  const open = tabGroup(tab)
  return (
    <div className="space-y-2">
      <nav
        aria-label="Workspace sections"
        className="flex gap-1 overflow-x-auto border-b text-sm font-medium text-muted-foreground"
      >
        {WORKSPACE_TABS.map((g) => {
          const Icon = ICONS[g.id]
          const active = g.id === open.id
          return (
            <button
              key={g.id}
              type="button"
              aria-current={active ? 'true' : undefined}
              onClick={() => !active && onChange(g.pages[0].id)}
              className={cn(
                'inline-flex items-center gap-1.5 border-b-2 border-transparent px-3 py-2 whitespace-nowrap outline-none hover:text-foreground focus-visible:bg-accent',
                active && 'border-primary text-foreground',
              )}
            >
              <Icon className="hidden size-4 sm:block" /> {g.label}
            </button>
          )
        })}
      </nav>
      <TabsList
        aria-label={`${open.label} pages`}
        className={cn('h-auto flex-wrap', open.pages.length < 2 && 'sr-only')}
      >
        {open.pages.map((p) => (
          <TabsTrigger key={p.id} value={p.id}>
            {p.label}
          </TabsTrigger>
        ))}
      </TabsList>
    </div>
  )
}
