import { useState } from 'react'
import { ArrowRight, ChefHat } from 'lucide-react'
import { Link, useLocation, useNavigate } from 'react-router-dom'
import { extractApiError } from '../api/client'
import ErrorBanner from '../components/ErrorBanner'
import { useAuth } from '../hooks/useAuth'

export default function LoginPage() {
  const { login } = useAuth()
  const navigate = useNavigate()
  const location = useLocation()
  const redirectTarget = location.state?.from?.pathname || '/dashboard'

  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [submitting, setSubmitting] = useState(false)

  async function handleSubmit(e) {
    e.preventDefault()
    setError('')
    setSubmitting(true)
    try {
      await login({ email, password })
      navigate(redirectTarget, { replace: true })
    } catch (err) {
      setError(extractApiError(err, 'Invalid email or password.'))
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="relative flex min-h-screen items-center justify-center overflow-hidden bg-luxury-stage px-4 py-12 text-white">
      <div
        aria-hidden="true"
        className="pointer-events-none absolute -top-24 right-1/4 h-[130%] w-40 -skew-x-12 bg-gradient-to-b from-[#A31C1B]/35 to-transparent blur-3xl"
      />

      <div className="relative grid w-full max-w-4xl overflow-hidden rounded-3xl border border-white/10 bg-[#171717] shadow-luxury lg:grid-cols-12">
        <div className="relative hidden flex-col justify-between overflow-hidden border-r border-white/[0.08] bg-[#06110C] p-8 lg:col-span-5 lg:flex">
          <img
            src="/images/recipes/pasta.jpg"
            alt="Luxury dark studio pasta"
            className="absolute inset-0 h-full w-full object-cover opacity-35"
          />
          <div className="relative z-10">
            <Link to="/" className="flex items-center gap-2.5">
              <span className="flex h-9 w-9 items-center justify-center rounded-lg bg-[#A31C1B] text-white shadow-crimson">
                <ChefHat className="h-5 w-5" />
              </span>
              <span className="text-xs font-bold uppercase tracking-[0.22em] text-white">
                Fridge2Recipe<span className="text-[#A31C1B]">-AI</span>
              </span>
            </Link>
          </div>
          <div className="relative z-10">
            <p className="eyebrow-label">Member Access</p>
            <h2 className="mt-2 font-display text-4xl font-bold leading-tight text-white">
              Precision <span className="text-[#A31C1B]">Culinary</span> Workspace
            </h2>
            <p className="mt-3 text-xs leading-relaxed text-[#B0B0B0]">
              Access your private refrigerator scans, confirmed inventory, and
              personalized recipe intelligence.
            </p>
          </div>
        </div>

        <div className="p-8 sm:p-10 lg:col-span-7">
          <Link to="/" className="mb-6 flex items-center gap-2.5 lg:hidden">
            <span className="flex h-9 w-9 items-center justify-center rounded-lg bg-[#A31C1B] text-white">
              <ChefHat className="h-5 w-5" />
            </span>
            <span className="text-xs font-bold uppercase tracking-[0.22em]">
              Fridge2Recipe<span className="text-[#A31C1B]">-AI</span>
            </span>
          </Link>

          <span className="eyebrow-label">Authentication</span>
          <h1 className="mt-1 font-display text-4xl font-bold text-white">
            Welcome Back
          </h1>
          <p className="mt-1.5 text-sm text-[#B0B0B0]">
            Sign in to continue to your kitchen console.
          </p>

          <div className="mt-5">
            <ErrorBanner message={error} onDismiss={() => setError('')} />
          </div>

          <form onSubmit={handleSubmit} className="mt-6 space-y-5">
            <div>
              <label
                htmlFor="email"
                className="block text-[11px] font-semibold uppercase tracking-[0.16em] text-[#B0B0B0]"
              >
                Email address
              </label>
              <input
                id="email"
                type="email"
                required
                autoComplete="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="chef@example.com"
                className="mt-1.5 w-full rounded-xl border border-white/15 bg-[#06110C] px-4 py-3 text-sm text-white placeholder-[#B0B0B0]/50 outline-none transition focus:border-[#A31C1B]"
              />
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
                type="password"
                required
                autoComplete="current-password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                className="mt-1.5 w-full rounded-xl border border-white/15 bg-[#06110C] px-4 py-3 text-sm text-white outline-none transition focus:border-[#A31C1B]"
              />
            </div>

            <button
              type="submit"
              disabled={submitting}
              className="inline-flex w-full items-center justify-center gap-2 rounded-full bg-[#A31C1B] py-3 text-xs font-semibold uppercase tracking-[0.18em] text-white shadow-crimson transition hover:bg-[#BE2322] disabled:opacity-60"
            >
              {submitting ? 'Authenticating...' : 'Sign In'}
              <ArrowRight className="h-4 w-4" />
            </button>
          </form>

          <p className="mt-7 text-center text-xs text-[#B0B0B0]">
            New to Fridge2Recipe-AI?{' '}
            <Link
              to="/register"
              className="font-semibold uppercase tracking-wider text-[#A31C1B] hover:text-white"
            >
              Create Account
            </Link>
          </p>
        </div>
      </div>
    </div>
  )
}
