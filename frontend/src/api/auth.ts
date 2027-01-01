/** Accounts and session. The session id is an HttpOnly cookie: scripts never see or store it. */
import { queryOptions, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'

import { api, ApiError, unwrap } from './client'
import type { MeOut } from './types'

export const authKeys = {
  me: () => ['me'] as const,
  config: () => ['auth', 'config'] as const,
}

/** Pages that work without a session. */
const PUBLIC_PATHS = new Set(['/login', '/register', '/forgot-password', '/reset-password', '/verify-email'])
export const isPublicPath = (pathname: string) => PUBLIC_PATHS.has(pathname.replace(/\/+$/, ''))
export const isUnauthenticated = (error: unknown) => error instanceof ApiError && error.status === 401

/** Where to go after signing in: only paths of this app, never another site (open redirect). */
export function safeRedirect(target: string | undefined): string {
  if (!target?.startsWith('/')) return '/'
  try {
    const url = new URL(target, window.location.origin)
    if (url.origin !== window.location.origin || isPublicPath(url.pathname)) return '/'
    return url.pathname + url.search + url.hash
  } catch {
    return '/'
  }
}

/** One-time token of an e-mailed link (`#token=…`; fragments are never sent to a server). */
export const tokenFromHash = (hash: string) =>
  new URLSearchParams(hash.replace(/^#/, '')).get('token') ?? ''

export const meOptions = () =>
  queryOptions({
    queryKey: authKeys.me(),
    queryFn: async () => unwrap(await api.GET('/me')),
    staleTime: 5 * 60_000,
    retry: false,
  })

export function useAuthConfig() {
  return useQuery({
    queryKey: authKeys.config(),
    queryFn: async () => unwrap(await api.GET('/auth/config')),
    staleTime: 5 * 60_000,
  })
}

/** Start from an empty cache, so nothing loaded for the previous user is left. */
function useStartSession() {
  const qc = useQueryClient()
  return (me: MeOut) => {
    qc.clear()
    qc.setQueryData(authKeys.me(), me)
  }
}

export function useLogin() {
  const start = useStartSession()
  return useMutation({
    mutationFn: async (body: { email: string; password: string }) =>
      unwrap(await api.POST('/auth/login', { body })),
    onSuccess: start,
  })
}

export function useRegister() {
  return useMutation({
    mutationFn: async (body: { email: string; password: string }) =>
      unwrap(await api.POST('/auth/register', { body })),
  })
}

export function useVerifyEmail() {
  const start = useStartSession()
  return useMutation({
    mutationFn: async (body: { token: string; password: string }) =>
      unwrap(await api.POST('/auth/verify-email', { body })),
    onSuccess: start,
  })
}

export function useForgotPassword() {
  return useMutation({
    mutationFn: async (email: string) => {
      const res = await api.POST('/auth/forgot-password', { body: { email } })
      if (!res.response.ok) unwrap(res)
    },
  })
}

export function useResetPassword() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: async (body: { token: string; password: string }) => {
      const res = await api.POST('/auth/reset-password', { body })
      if (!res.response.ok) unwrap(res)
    },
    onSuccess: () => qc.removeQueries({ queryKey: authKeys.me() }), // every session has ended
  })
}

export function useChangePassword() {
  return useMutation({
    mutationFn: async (body: { current_password: string; new_password: string }) =>
      unwrap(await api.POST('/auth/change-password', { body })),
  })
}

export function useLogout() {
  return useMutation({
    mutationFn: async () => {
      const res = await api.POST('/auth/logout')
      if (!res.response.ok) unwrap(res)
    },
    // A full page load also drops map tiles and everything else held in memory.
    onSuccess: () => window.location.assign('/login'),
  })
}
