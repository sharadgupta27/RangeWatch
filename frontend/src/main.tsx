import { MutationCache, QueryCache, QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { createRouter, RouterProvider } from '@tanstack/react-router'
import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'

import { authKeys, isPublicPath, isUnauthenticated } from './api/auth'
import { initTheme } from './lib/theme'
import { routeTree } from './routeTree.gen'
import './styles/globals.css'

initTheme()

/** The session ended while the dashboard was open (expired, signed out elsewhere). */
function onRequestError(error: unknown) {
  const { pathname, href } = router.state.location
  if (!isUnauthenticated(error) || isPublicPath(pathname)) return
  queryClient.removeQueries({ queryKey: authKeys.me() })
  void router.navigate({ to: '/login', search: { redirect: href } })
}

const queryClient = new QueryClient({
  queryCache: new QueryCache({ onError: onRequestError }),
  mutationCache: new MutationCache({ onError: onRequestError }),
  defaultOptions: {
    queries: { staleTime: 15_000, refetchOnWindowFocus: false, retry: 1 },
  },
})

const router = createRouter({
  routeTree,
  context: { queryClient },
  defaultPreload: 'intent',
  defaultPreloadStaleTime: 0, // let TanStack Query own freshness
  scrollRestoration: true,
})

declare module '@tanstack/react-router' {
  interface Register {
    router: typeof router
  }
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <RouterProvider router={router} />
    </QueryClientProvider>
  </StrictMode>,
)
