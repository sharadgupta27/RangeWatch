import { useForm } from '@tanstack/react-form'
import { createFileRoute, Link, useNavigate, useRouterState } from '@tanstack/react-router'
import { z } from 'zod'

import { tokenFromHash, useAuthConfig, useResetPassword } from '@/api/auth'
import { AuthCard, authLink, FormError, FormField, SubmitButton } from '@/components/auth/AuthCard'
import { MISMATCH, newPasswordFields, passwordsMatch } from '@/components/auth/authSchema'

export const Route = createFileRoute('/reset-password')({ component: ResetPasswordPage })

function ResetPasswordPage() {
  const token = useRouterState({ select: (s) => tokenFromHash(s.location.hash) })
  const navigate = useNavigate()
  const config = useAuthConfig()
  const reset = useResetPassword()
  const min = config.data?.password_min_length ?? 12
  const form = useForm({
    defaultValues: { password: '', confirm: '' },
    validators: { onSubmit: z.object(newPasswordFields(min)).refine(passwordsMatch, MISMATCH) },
    onSubmit: async ({ value }) => {
      try {
        await reset.mutateAsync({ token, password: value.password })
      } catch {
        return // shown below the fields
      }
      // Replace: the used link should not stay one "back" away.
      await navigate({ to: '/login', search: { notice: 'password-reset' }, replace: true })
    },
  })
  return (
    <AuthCard
      title="Choose a new password"
      description="This signs you out on every device."
      footer={
        <Link to="/forgot-password" className={authLink}>
          Request a new link
        </Link>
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
                label="New password"
                type="password"
                autoComplete="new-password"
                hint={`At least ${min} characters. Several unrelated words work well.`}
                autoFocus
              />
            )}
          </form.Field>
          <form.Field name="confirm">
            {(field) => (
              <FormField field={field} label="Repeat password" type="password" autoComplete="new-password" />
            )}
          </form.Field>
          <FormError error={reset.error} />
          <SubmitButton pending={reset.isPending}>Change password</SubmitButton>
        </form>
      ) : (
        <p className="text-sm text-destructive">This link is incomplete. Copy the whole address from the e-mail.</p>
      )}
    </AuthCard>
  )
}
