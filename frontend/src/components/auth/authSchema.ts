import { z } from 'zod'

export const emailField = z.string().trim().pipe(z.email('Enter a valid e-mail address'))
export const requiredPassword = z.string().min(1, 'Enter your password')

/** New password typed twice. The server also refuses predictable passwords. */
export const newPasswordFields = (min: number) => ({
  password: z.string().min(min, `Use at least ${min} characters`).max(128, 'Use at most 128 characters'),
  confirm: z.string(),
})
export const passwordsMatch = (v: { password: string; confirm: string }) => v.password === v.confirm
export const MISMATCH = { path: ['confirm'], message: 'The passwords do not match' }
