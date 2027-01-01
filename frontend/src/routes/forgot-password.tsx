import { useForm } from '@tanstack/react-form'
import { createFileRoute, Link } from '@tanstack/react-router'
import { z } from 'zod'

import { useAuthConfig, useForgotPassword } from '@/api/auth'
import { AuthCard, authLink, FormError, FormField, SubmitButton } from '@/components/auth/AuthCard'
import { emailField } from '@/components/auth/authSchema'

export const Route = createFileRoute('/forgot-password')({ component: ForgotPasswordPage })

function ForgotPasswordPage() {
  const config = useAuthConfig()
  const forgot = useForgotPassword()
  const form = useForm({
    defaultValues: { email: '' },
    validators: { onSubmit: z.object({ email: emailField }) },
    onSubmit: ({ value }) => forgot.mutate(value.email.trim()),
  })
  const back = (
    <Link to="/login" className={authLink}>
      Back to sign in
    </Link>
  )

  if (config.data && !config.data.email_enabled) {
    return (
      <AuthCard title="Reset your password" footer={back}>
        <p className="text-sm text-muted-foreground">
          This server cannot send e-mail. Ask its administrator for a reset link.
        </p>
      </AuthCard>
    )
  }
  if (forgot.isSuccess) {
    return (
      <AuthCard title="Check your inbox" footer={back}>
        <p className="text-sm text-muted-foreground">
          If <strong>{forgot.variables}</strong> has an account, we sent a link to choose a new
          password. It works once and expires soon.
        </p>
      </AuthCard>
    )
  }
  return (
    <AuthCard
      title="Reset your password"
      description="Enter your e-mail address and we will send you a link to choose a new password."
      footer={back}
    >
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
        <FormError error={forgot.error} />
        <SubmitButton pending={forgot.isPending}>Send reset link</SubmitButton>
      </form>
    </AuthCard>
  )
}
