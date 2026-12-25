import { useEffect, useState } from 'react'
import {
  ArrowRight,
  Camera,
  CheckCircle2,
  ChefHat,
  Heart,
  ScanLine,
  UtensilsCrossed,
} from 'lucide-react'
import { Link } from 'react-router-dom'
import { extractApiError } from '../api/client'
import { fetchDashboardSummary } from '../api/userApi'
import AppLayout from '../components/AppLayout'
import EmptyState from '../components/EmptyState'
import ErrorBanner from '../components/ErrorBanner'
import LoadingSpinner from '../components/LoadingSpinner'
import StatCard from '../components/StatCard'
import { useAuth } from '../hooks/useAuth'

export default function DashboardPage() {
  const { user } = useAuth()
  const [summary, setSummary] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    let active = true
    fetchDashboardSummary()
      .then((data) => {
        if (active) setSummary(data)
      })
      .catch((err) => {
        if (active) setError(extractApiError(err, 'Failed to load dashboard summary.'))
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [])

  const stats = summary?.stats || {
    total_scans: 0,
    detected_ingredients: 0,
    confirmed_ingredients: 0,
    available_recipes: 0,
    recently_cooked_recipes: 0,
    favorite_recipes: 0,
  }
  const recentScans = summary?.recent_scans || []

  return (
    <AppLayout
      title={`Welcome, ${user?.full_name || user?.username || 'Chef'}`}
      subtitle="Real-time overview of your refrigerator scans, verified ingredients, and culinary sessions."
      actions={
        <Link
          to="/scanner"
          className="inline-flex items-center gap-2 rounded-full bg-[#A31C1B] px-5 py-2.5 text-xs font-semibold uppercase tracking-[0.16em] text-white shadow-crimson transition hover:bg-[#BE2322]"
        >
          <Camera className="h-4 w-4" />
          Scan Refrigerator
        </Link>
      }
    >
      {error && (
        <div className="mb-6">
          <ErrorBanner message={error} onDismiss={() => setError('')} />
        </div>
      )}

      {loading ? (
        <LoadingSpinner label="Loading your kitchen telemetry..." />
      ) : (
        <>
          <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
            <StatCard
              label="Total Scans"
              value={stats.total_scans}
              hint="Uploaded or captured"
              icon={ScanLine}
            />
            <StatCard
              label="Detected Items"
              value={stats.detected_ingredients}
              hint={`${stats.confirmed_ingredients} confirmed`}
              icon={CheckCircle2}
            />
            <StatCard
              label="Recipe Archive"
              value={stats.available_recipes}
              hint="Curated dishes"
              icon={UtensilsCrossed}
            />
            <StatCard
              label="Recently Cooked"
              value={stats.recently_cooked_recipes}
              hint="Completed sessions"
              icon={ChefHat}
            />
            <StatCard
              label="Favorites"
              value={stats.favorite_recipes}
              hint="Saved dishes"
              icon={Heart}
            />
          </section>

          <section className="mt-10 grid gap-6 lg:grid-cols-12">
            <div className="lg:col-span-8">
              <div className="mb-4 flex items-center justify-between">
                <div>
                  <span className="eyebrow-label">Vision Log</span>
                  <h2 className="mt-0.5 font-display text-2xl font-bold text-white">
                    Recent Refrigerator Scans
                  </h2>
                </div>
                <Link
                  to="/history"
                  className="inline-flex items-center gap-1 text-xs font-semibold uppercase tracking-wider text-[#A31C1B] hover:text-white"
                >
                  View All <ArrowRight className="h-3.5 w-3.5" />
                </Link>
              </div>

              {recentScans.length === 0 ? (
                <EmptyState
                  icon={Camera}
                  title="No refrigerator scans yet"
                  description="Upload a photo of your refrigerator or use your camera to detect ingredients with interactive bounding boxes."
                  actionLabel="Start First Scan"
                  actionTo="/scanner"
                />
              ) : (
                <div className="overflow-hidden rounded-2xl border border-white/[0.08] bg-[#171717] shadow-luxury">
                  <ul className="divide-y divide-white/[0.06]">
                    {recentScans.map((scan) => (
                      <li
                        key={scan.id}
                        className="flex flex-wrap items-center justify-between gap-3 px-6 py-4 transition hover:bg-white/[0.02]"
                      >
                        <div>
                          <p className="font-display text-xl font-semibold text-white">
                            Scan #{scan.id}{' '}
                            <span className="ml-2 font-mono text-xs font-normal text-[#B0B0B0]">
                              {scan.image_format} · {scan.image_width}×{scan.image_height}
                            </span>
                          </p>
                          <p className="mt-0.5 text-xs text-[#B0B0B0]">
                            {new Date(scan.created_at).toLocaleString()} · Status:{' '}
                            <span className="font-semibold uppercase tracking-wider text-emerald-400">
                              {scan.status}
                            </span>
                          </p>
                        </div>
                        <Link
                          to={`/scans/${scan.id}`}
                          className="rounded-full border border-white/15 bg-[#06110C] px-4 py-1.5 text-[11px] font-semibold uppercase tracking-[0.15em] text-white transition hover:border-[#A31C1B] hover:bg-[#A31C1B]"
                        >
                          Inspect Scan
                        </Link>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>

            <div className="lg:col-span-4">
              <span className="eyebrow-label">Taste Profile</span>
              <h2 className="mb-4 mt-0.5 font-display text-2xl font-bold text-white">
                Dietary Preferences
              </h2>
              <div className="rounded-2xl border border-white/[0.08] bg-[#171717] p-6 shadow-luxury">
                {user?.dietary_preferences?.length ? (
                  <div className="flex flex-wrap gap-2">
                    {user.dietary_preferences.map((tag) => (
                      <span
                        key={tag}
                        className="rounded-full border border-[#A31C1B]/50 bg-[#06110C] px-3.5 py-1 text-xs font-semibold uppercase tracking-wider text-white"
                      >
                        {tag}
                      </span>
                    ))}
                  </div>
                ) : (
                  <p className="text-sm leading-relaxed text-[#B0B0B0]">
                    No dietary filters saved yet. Calibrate preferences to tailor
                    recommendation rankings.
                  </p>
                )}

                <div className="mt-6 border-t border-white/[0.08] pt-4">
                  <Link
                    to="/profile"
                    className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-[#A31C1B] hover:text-white"
                  >
                    Manage Profile &amp; Preferences <ArrowRight className="h-3.5 w-3.5" />
                  </Link>
                </div>
              </div>
            </div>
          </section>
        </>
      )}
    </AppLayout>
  )
}
