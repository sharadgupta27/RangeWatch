import { useForm } from '@tanstack/react-form'
import { createFileRoute, Link, useNavigate } from '@tanstack/react-router'
import { z } from 'zod'

import { useAuthConfig, useRegister } from '@/api/auth'
import { AuthCard, authLink, FormError, FormField, SubmitButton } from '@/components/auth/AuthCard'
import { emailField, MISMATCH, newPasswordFields, passwordsMatch } from '@/components/auth/authSchema'

export const Route = createFileRoute('/register')({ component: RegisterPage })

function RegisterPage() {
  const navigate = useNavigate()
  const config = useAuthConfig()
  const register = useRegister()
  const min = config.data?.password_min_length ?? 12
  const form = useForm({
    defaultValues: { email: '', password: '', confirm: '' },
    validators: {
      onSubmit: z.object({ email: emailField, ...newPasswordFields(min) }).refine(passwordsMatch, MISMATCH),
    },
    onSubmit: async ({ value }) => {
      try {
        const res = await register.mutateAsync({ email: value.email.trim(), password: value.password })
        if (!res.email_verification_required) {
          await navigate({ to: '/login', search: { notice: 'registered' } })
        }
      } catch {
        // shown below the fields
      }
    },
  })
  const signIn = (
    <p>
      Already have an account?{' '}
      <Link to="/login" className={authLink}>
        Sign in
      </Link>
    </p>
  )

  if (config.data && !config.data.registration_enabled) {
    return (
      <AuthCard title="Create an account" footer={signIn}>
        <p className="text-sm text-muted-foreground">
          Registration is closed on this server. Ask its administrator for an account.
        </p>
      </AuthCard>
    )
  }
  if (register.data?.email_verification_required) {
    return (
      <AuthCard title="Check your inbox" footer={signIn}>
        <p className="text-sm text-muted-foreground">
          We sent an e-mail to <strong>{register.variables?.email}</strong>. Open the link in it to
          finish creating your account. The link expires in 24 hours.
        </p>
      </AuthCard>
    )
  }
  return (
    <AuthCard title="Create an account" footer={signIn}>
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
            <FormField
              field={field}
              label="Password"
              type="password"
              autoComplete="new-password"
              hint={`At least ${min} characters. Several unrelated words work well.`}
            />
          )}
        </form.Field>
        <form.Field name="confirm">
          {(field) => (
            <FormField field={field} label="Repeat password" type="password" autoComplete="new-password" />
          )}
        </form.Field>
        <FormError error={register.error} />
        <SubmitButton pending={register.isPending}>Create account</SubmitButton>
      </form>
    </AuthCard>
  )
}
