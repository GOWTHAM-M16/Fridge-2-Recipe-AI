import { useState } from 'react'
import { ArrowRight, ChefHat } from 'lucide-react'
import { Link, useNavigate } from 'react-router-dom'
import { extractApiError } from '../api/client'
import ErrorBanner from '../components/ErrorBanner'
import { useAuth } from '../hooks/useAuth'

export default function RegisterPage() {
  const { register } = useAuth()
  const navigate = useNavigate()
  const [form, setForm] = useState({
    email: '',
    username: '',
    full_name: '',
    password: '',
    confirmPassword: '',
  })
  const [error, setError] = useState('')
  const [submitting, setSubmitting] = useState(false)

  function handleChange(e) {
    setForm((prev) => ({ ...prev, [e.target.name]: e.target.value }))
  }

  async function handleSubmit(e) {
    e.preventDefault()
    setError('')

    if (form.password !== form.confirmPassword) {
      setError('Passwords do not match.')
      return
    }
    if (form.password.length < 8) {
      setError('Password must be at least 8 characters with at least one letter and one digit.')
      return
    }

    setSubmitting(true)
    try {
      await register({
        email: form.email,
        username: form.username,
        full_name: form.full_name || null,
        password: form.password,
      })
      navigate('/dashboard', { replace: true })
    } catch (err) {
      setError(extractApiError(err, 'Unable to create account.'))
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="relative flex min-h-screen items-center justify-center overflow-hidden bg-luxury-stage px-4 py-12 text-white">
      <div
        aria-hidden="true"
        className="pointer-events-none absolute -top-24 left-1/4 h-[130%] w-40 -skew-x-12 bg-gradient-to-b from-[#A31C1B]/35 to-transparent blur-3xl"
      />

      <div className="relative w-full max-w-lg rounded-3xl border border-white/10 bg-[#171717] p-8 shadow-luxury sm:p-10">
        <Link to="/" className="mb-6 flex items-center gap-2.5">
          <span className="flex h-9 w-9 items-center justify-center rounded-lg bg-[#A31C1B] text-white shadow-crimson">
            <ChefHat className="h-5 w-5" />
          </span>
          <span className="text-xs font-bold uppercase tracking-[0.24em] text-white">
            Fridge2Recipe<span className="text-[#A31C1B]">-AI</span>
          </span>
        </Link>

        <span className="eyebrow-label">Create Private Profile</span>
        <h1 className="mt-1 font-display text-4xl font-bold text-white">
          Join the Kitchen
        </h1>
        <p className="mt-1.5 text-sm text-[#B0B0B0]">
          Private kitchen profile for your refrigerator scans, pantry staples, and favorite recipes.
        </p>

        <div className="mt-5">
          <ErrorBanner message={error} onDismiss={() => setError('')} />
        </div>

        <form onSubmit={handleSubmit} className="mt-6 space-y-4">
          <div>
            <label
              htmlFor="email"
              className="block text-[11px] font-semibold uppercase tracking-[0.16em] text-[#B0B0B0]"
            >
              Email address
            </label>
            <input
              id="email"
              name="email"
              type="email"
              required
              autoComplete="email"
              value={form.email}
              onChange={handleChange}
              placeholder="chef@example.com"
              className="mt-1.5 w-full rounded-xl border border-white/15 bg-[#06110C] px-4 py-2.5 text-sm text-white placeholder-[#B0B0B0]/50 outline-none focus:border-[#A31C1B]"
            />
          </div>

          <div className="grid gap-4 sm:grid-cols-2">
            <div>
              <label
                htmlFor="username"
                className="block text-[11px] font-semibold uppercase tracking-[0.16em] text-[#B0B0B0]"
              >
                Username
              </label>
              <input
                id="username"
                name="username"
                type="text"
                required
                minLength={3}
                maxLength={32}
                value={form.username}
                onChange={handleChange}
                placeholder="home_chef"
                className="mt-1.5 w-full rounded-xl border border-white/15 bg-[#06110C] px-4 py-2.5 text-sm text-white placeholder-[#B0B0B0]/50 outline-none focus:border-[#A31C1B]"
              />
            </div>

            <div>
              <label
                htmlFor="full_name"
                className="block text-[11px] font-semibold uppercase tracking-[0.16em] text-[#B0B0B0]"
              >
                Full name (optional)
              </label>
              <input
                id="full_name"
                name="full_name"
                type="text"
                maxLength={120}
                value={form.full_name}
                onChange={handleChange}
                placeholder="Aarav Mehta"
                className="mt-1.5 w-full rounded-xl border border-white/15 bg-[#06110C] px-4 py-2.5 text-sm text-white placeholder-[#B0B0B0]/50 outline-none focus:border-[#A31C1B]"
              />
            </div>
          </div>

          <div>
            <label
              htmlFor="password"
              className="block text-[11px] font-semibold uppercase tracking-[0.16em] text-[#B0B0B0]"
            >
              Password
            </label>
            <input
              id="password"
              name="password"
              type="password"
              required
              minLength={8}
              autoComplete="new-password"
              value={form.password}
              onChange={handleChange}
              placeholder="Min 8 chars, letter + number"
              className="mt-1.5 w-full rounded-xl border border-white/15 bg-[#06110C] px-4 py-2.5 text-sm text-white placeholder-[#B0B0B0]/50 outline-none focus:border-[#A31C1B]"
            />
          </div>

          <div>
            <label
              htmlFor="confirmPassword"
              className="block text-[11px] font-semibold uppercase tracking-[0.16em] text-[#B0B0B0]"
            >
              Confirm password
            </label>
            <input
              id="confirmPassword"
              name="confirmPassword"
              type="password"
              required
              autoComplete="new-password"
              value={form.confirmPassword}
              onChange={handleChange}
              className="mt-1.5 w-full rounded-xl border border-white/15 bg-[#06110C] px-4 py-2.5 text-sm text-white outline-none focus:border-[#A31C1B]"
            />
          </div>

          <button
            type="submit"
            disabled={submitting}
            className="mt-2 inline-flex w-full items-center justify-center gap-2 rounded-full bg-[#A31C1B] py-3 text-xs font-semibold uppercase tracking-[0.18em] text-white shadow-crimson transition hover:bg-[#BE2322] disabled:opacity-60"
          >
            {submitting ? 'Creating Account...' : 'Create Account'}
            <ArrowRight className="h-4 w-4" />
          </button>
        </form>

        <p className="mt-6 text-center text-xs text-[#B0B0B0]">
          Already registered?{' '}
          <Link
            to="/login"
            className="font-semibold uppercase tracking-wider text-[#A31C1B] hover:text-white"
          >
            Sign In
          </Link>
        </p>
      </div>
    </div>
  )
}
