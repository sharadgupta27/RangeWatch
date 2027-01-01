import { useForm } from '@tanstack/react-form'
import { createFileRoute, Link, useNavigate, useRouterState } from '@tanstack/react-router'
import { z } from 'zod'

import { tokenFromHash, useVerifyEmail } from '@/api/auth'
import { AuthCard, authLink, FormError, FormField, SubmitButton } from '@/components/auth/AuthCard'
import { requiredPassword } from '@/components/auth/authSchema'

export const Route = createFileRoute('/verify-email')({ component: VerifyEmailPage })

function VerifyEmailPage() {
  const token = useRouterState({ select: (s) => tokenFromHash(s.location.hash) })
  const navigate = useNavigate()
  const verify = useVerifyEmail()
  const form = useForm({
    defaultValues: { password: '' },
    validators: { onSubmit: z.object({ password: requiredPassword }) },
    onSubmit: async ({ value }) => {
      try {
        await verify.mutateAsync({ token, password: value.password })
      } catch {
        return // shown below the field
      }
      await navigate({ to: '/', replace: true })
    },
  })
  return (
    <AuthCard
      title="Confirm your account"
      description="Enter the password you chose when you created the account."
      footer={
        <p>
          Link expired?{' '}
          <Link to="/login" className={authLink}>
            Sign in
          </Link>{' '}
          to get a new one.
        </p>
      }
    >
      {token ? (
        <form
          className="space-y-4"
          noValidate
          onSubmit={(e) => {
            e.preventDefault()
            void form.handleSubmit()
          }}
        >
          <form.Field name="password">
            {(field) => (
              <FormField
                field={field}
                label="Password"
                type="password"
                autoComplete="current-password"
                autoFocus
              />
            )}
          </form.Field>
          <FormError error={verify.error} />
          <SubmitButton pending={verify.isPending}>Confirm and sign in</SubmitButton>
        </form>
      ) : (
        <p className="text-sm text-destructive">This link is incomplete. Copy the whole address from the e-mail.</p>
      )}
    </AuthCard>
  )
}
