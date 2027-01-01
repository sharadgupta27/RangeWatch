import { Loader2 } from 'lucide-react'
import type { ReactNode } from 'react'

import { Alert, AlertDescription } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'

/** Frame of the sign-in, registration and password pages. */
export function AuthCard({
  title,
  description,
  children,
  footer,
}: {
  title: string
  description?: ReactNode
  children: ReactNode
  footer?: ReactNode
}) {
  return (
    <Card>
      <div className="flex flex-col gap-1 px-5 pt-5">
        <h1 className="text-lg font-semibold tracking-tight">{title}</h1>
        {description && <CardDescription>{description}</CardDescription>}
      </div>
      <CardContent className="space-y-4">
        {children}
        {footer && <div className="space-y-1 text-center text-xs text-muted-foreground">{footer}</div>}
      </CardContent>
    </Card>
  )
}

function firstError(errors: unknown[]): string | undefined {
  const e = errors[0] as { message?: string } | string | undefined
  return typeof e === 'string' ? e : e?.message
}

/** The parts of a TanStack Form text field these forms need. */
interface TextField {
  name: string
  state: { value: string; meta: { errors: unknown[] } }
  handleChange: (value: string) => void
  handleBlur: () => void
}

export function FormField({
  field,
  label,
  type,
  autoComplete,
  hint,
  autoFocus,
}: {
  field: TextField
  label: string
  type: 'email' | 'password'
  /** Lets password managers fill and save the right thing. */
  autoComplete: 'username' | 'current-password' | 'new-password'
  hint?: string
  autoFocus?: boolean
}) {
  const error = firstError(field.state.meta.errors)
  const noteId = `${field.name}-note`
  return (
    <div className="space-y-1.5">
      <Label htmlFor={field.name}>{label}</Label>
      <Input
        id={field.name}
        name={field.name}
        type={type}
        autoComplete={autoComplete}
        autoFocus={autoFocus}
        value={field.state.value}
        onChange={(e) => field.handleChange(e.target.value)}
        onBlur={field.handleBlur}
        aria-invalid={!!error}
        aria-describedby={error || hint ? noteId : undefined}
      />
      {(error || hint) && (
        <p id={noteId} className={error ? 'text-xs text-destructive' : 'text-xs text-muted-foreground'}>
          {error ?? hint}
        </p>
      )}
    </div>
  )
}

export function FormError({ error }: { error: Error | null }) {
  if (!error) return null
  return (
    <Alert variant="destructive">
      <AlertDescription>{error.message}</AlertDescription>
    </Alert>
  )
}

export function SubmitButton({ pending, children }: { pending: boolean; children: ReactNode }) {
  return (
    <Button type="submit" className="w-full" disabled={pending}>
      {pending && <Loader2 className="animate-spin" />} {children}
    </Button>
  )
}

export const authLink = 'text-primary hover:underline'
