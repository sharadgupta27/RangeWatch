import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { createMemoryHistory, createRouter, RouterProvider } from '@tanstack/react-router'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { safeRedirect, tokenFromHash } from '@/api/auth'
import { api } from '@/api/client'
import { routeTree } from '@/routeTree.gen'

vi.mock('@/api/client', async (original) => ({
  ...(await original<typeof import('@/api/client')>()),
  api: { GET: vi.fn(), POST: vi.fn(), PUT: vi.fn(), DELETE: vi.fn() },
}))

const ok = (data: unknown, status = 200) => ({ data, response: new Response(null, { status }) })
const fail = (status: number, detail: string) => ({
  error: { detail },
  response: new Response(null, { status }),
})
const config = {
  auth_mode: 'password',
  registration_enabled: true,
  email_enabled: true,
  password_min_length: 12,
}

function open(path: string, overrides: Partial<typeof config> = {}) {
  vi.mocked(api.GET).mockImplementation(((url: string) =>
    Promise.resolve(
      url === '/auth/config' ? ok({ ...config, ...overrides }) : fail(401, 'Not signed in'),
    )) as never)
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const router = createRouter({
    routeTree,
    context: { queryClient },
    history: createMemoryHistory({ initialEntries: [path] }),
  })
  render(
    <QueryClientProvider client={queryClient}>
      <RouterProvider router={router as never} />
    </QueryClientProvider>,
  )
  return router
}

const type = async (label: string, value: string) =>
  fireEvent.change(await screen.findByLabelText(label), { target: { value } })

beforeEach(() => vi.mocked(api.POST).mockReset())

describe('safeRedirect', () => {
  it('only accepts paths of this app', () => {
    expect(safeRedirect('/species/42?q=a')).toBe('/species/42?q=a')
    for (const bad of ['https://evil.example', '//evil.example', '/\\evil.example', 'javascript:alert(1)', '/login', undefined])
      expect(safeRedirect(bad)).toBe('/')
  })
})

it('reads the one-time token from the fragment', () => {
  expect(tokenFromHash('#token=a-b_c')).toBe('a-b_c')
  expect(tokenFromHash('')).toBe('')
})

describe('sign-in pages', () => {
  it('sends visitors without a session to the sign-in page and remembers the target', async () => {
    const router = open('/validation')
    await screen.findByRole('heading', { name: 'Sign in' })
    expect(router.state.location.pathname).toBe('/login')
    expect(router.state.location.search).toMatchObject({ redirect: '/validation' })
  })

  it('shows the server error for a failed sign-in', async () => {
    vi.mocked(api.POST).mockResolvedValue(fail(401, 'Wrong e-mail address or password') as never)
    open('/login')
    await type('E-mail', 'ana@example.org')
    await type('Password', 'nope')
    fireEvent.click(screen.getByRole('button', { name: 'Sign in' }))
    expect(await screen.findByText('Wrong e-mail address or password')).toBeInTheDocument()
  })

  it('checks a new password before registering, then asks to confirm the address', async () => {
    vi.mocked(api.POST).mockResolvedValue(ok({ email_verification_required: true }, 202) as never)
    open('/register')
    await type('E-mail', 'ana@example.org')
    await type('Password', 'correct horse battery')
    await type('Repeat password', 'something else')
    const submit = screen.getByRole('button', { name: 'Create account' })
    fireEvent.click(submit)
    expect(await screen.findByText('The passwords do not match')).toBeInTheDocument()
    expect(api.POST).not.toHaveBeenCalled()
    await type('Repeat password', 'correct horse battery')
    fireEvent.click(submit)
    expect(await screen.findByText('Check your inbox')).toBeInTheDocument()
  })

  it('resets the password with the token of the link', async () => {
    vi.mocked(api.POST).mockResolvedValue({ response: new Response(null, { status: 204 }) } as never)
    const router = open('/reset-password#token=abc')
    await type('New password', 'purple tractor umbrella')
    await type('Repeat password', 'purple tractor umbrella')
    fireEvent.click(screen.getByRole('button', { name: 'Change password' }))
    await waitFor(() => expect(router.state.location.pathname).toBe('/login'))
    expect(api.POST).toHaveBeenCalledWith('/auth/reset-password', {
      body: { token: 'abc', password: 'purple tractor umbrella' },
    })
  })

  it('explains what to do when the server cannot send e-mail', async () => {
    open('/forgot-password', { email_enabled: false })
    expect(await screen.findByText(/Ask its administrator for a reset link/)).toBeInTheDocument()
  })
})
