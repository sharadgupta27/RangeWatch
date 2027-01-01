import { useForm } from '@tanstack/react-form'
import { createFileRoute, Link, useRouter } from '@tanstack/react-router'
import { z } from 'zod'

import { safeRedirect, useAuthConfig, useLogin } from '@/api/auth'
import { AuthCard, authLink, FormError, FormField, SubmitButton } from '@/components/auth/AuthCard'
import { emailField, requiredPassword } from '@/components/auth/authSchema'
import { Alert, AlertDescription } from '@/components/ui/alert'

export const Route = createFileRoute('/login')({
  validateSearch: z.object({
    redirect: z.string().max(2000).optional().catch(undefined),
    notice: z.enum(['registered', 'password-reset']).optional().catch(undefined),
  }),
  component: LoginPage,
})

const NOTICES = {
  registered: 'Your account is ready. Sign in to continue.',
  'password-reset': 'Your password was changed. Sign in with the new one.',
}

function LoginPage() {
  const { redirect, notice } = Route.useSearch()
  const router = useRouter()
  const config = useAuthConfig()
  const login = useLogin()
  const form = useForm({
    defaultValues: { email: '', password: '' },
    validators: { onSubmit: z.object({ email: emailField, password: requiredPassword }) },
    onSubmit: async ({ value }) => {
      try {
        await login.mutateAsync({ email: value.email.trim(), password: value.password })
      } catch {
        return // shown below the fields
      }
      router.history.push(safeRedirect(redirect))
    },
  })

  if (config.data && config.data.auth_mode !== 'password') {
    return (
      <AuthCard title="Sign in">
        <p className="text-sm text-muted-foreground">
          {config.data.auth_mode === 'header' ? (
            'Sign in through your organisation’s sign-in page, then reload this one.'
          ) : (
            <Link to="/" className={authLink}>
              This server does not need a sign-in. Open the dashboard
            </Link>
          )}
        </p>
      </AuthCard>
    )
  }
  return (
    <AuthCard
      title="Sign in"
      footer={
        config.data?.registration_enabled && (
          <p>
            No account yet?{' '}
            <Link to="/register" className={authLink}>
              Create one
            </Link>
          </p>
        )
      }
    >
      {notice && (
        <Alert variant="info">
          <AlertDescription>{NOTICES[notice]}</AlertDescription>
        </Alert>
      )}
      <form
        className="space-y-4"
        noValidate
        onSubmit={(e) => {
          e.preventDefault()
          void form.handleSubmit()
        }}
      >
        <form.Field name="email">
          {(field) => <FormField field={field} label="E-mail" type="email" autoComplete="username" autoFocus />}
        </form.Field>
        <form.Field name="password">
          {(field) => (
            <FormField field={field} label="Password" type="password" autoComplete="current-password" />
          )}
        </form.Field>
        <FormError error={login.error} />
        <SubmitButton pending={login.isPending}>Sign in</SubmitButton>
        <p className="text-center text-xs">
          <Link to="/forgot-password" className={authLink}>
            Forgot your password?
          </Link>
        </p>
      </form>
    </AuthCard>
  )
}
