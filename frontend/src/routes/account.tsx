import { useForm } from '@tanstack/react-form'
import { useQuery } from '@tanstack/react-query'
import { createFileRoute } from '@tanstack/react-router'
import { z } from 'zod'

import { meOptions, useAuthConfig, useChangePassword } from '@/api/auth'
import { AuthCard, FormError, FormField, SubmitButton } from '@/components/auth/AuthCard'
import { MISMATCH, newPasswordFields, passwordsMatch, requiredPassword } from '@/components/auth/authSchema'

export const Route = createFileRoute('/account')({ component: AccountPage })

const ROLE_TEXT = {
  viewer: 'Viewer: you can see everything. Ask the administrator for the analyst role to run analyses.',
  analyst: 'Analyst: you can run analyses, upload data and change settings.',
  curator: 'Curator: you can also confirm native ranges and annotate records.',
}

function AccountPage() {
  const me = useQuery(meOptions())
  const config = useAuthConfig()
  const change = useChangePassword()
  const min = config.data?.password_min_length ?? 12
  const form = useForm({
    defaultValues: { current: '', password: '', confirm: '' },
    validators: {
      onSubmit: z
        .object({ current: requiredPassword, ...newPasswordFields(min) })
        .refine(passwordsMatch, MISMATCH),
    },
    onSubmit: async ({ value, formApi }) => {
      try {
        await change.mutateAsync({ current_password: value.current, new_password: value.password })
        formApi.reset()
      } catch {
        // shown below the fields
      }
    },
  })
  if (!me.data) return null
  return (
    <div className="mx-auto max-w-sm space-y-4">
      <AuthCard title="Your account" description={me.data.user}>
        <p className="text-sm">{ROLE_TEXT[me.data.role]}</p>
      </AuthCard>
      {me.data.auth_mode === 'password' && (
        <AuthCard title="Change password" description="This signs you out on every other device.">
          <form
            className="space-y-4"
            noValidate
            onSubmit={(e) => {
              e.preventDefault()
              void form.handleSubmit()
            }}
          >
            <form.Field name="current">
              {(field) => (
                <FormField
                  field={field}
                  label="Current password"
                  type="password"
                  autoComplete="current-password"
                />
              )}
            </form.Field>
            <form.Field name="password">
              {(field) => (
                <FormField
                  field={field}
                  label="New password"
                  type="password"
                  autoComplete="new-password"
                  hint={`At least ${min} characters.`}
                />
              )}
            </form.Field>
            <form.Field name="confirm">
              {(field) => (
                <FormField
                  field={field}
                  label="Repeat new password"
                  type="password"
                  autoComplete="new-password"
                />
              )}
            </form.Field>
            <FormError error={change.error} />
            {change.isSuccess && (
              <p role="status" className="text-xs text-primary">
                Your password was changed.
              </p>
            )}
            <SubmitButton pending={change.isPending}>Change password</SubmitButton>
          </form>
        </AuthCard>
      )}
    </div>
  )
}
