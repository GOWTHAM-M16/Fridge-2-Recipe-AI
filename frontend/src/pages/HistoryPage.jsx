import { useEffect, useState } from 'react'
import { Camera, ChefHat, Star } from 'lucide-react'
import { Link } from 'react-router-dom'
import { extractApiError } from '../api/client'
import { fetchCookingHistory } from '../api/cookAlongApi'
import { fetchMyRatings, fetchMyScans } from '../api/userApi'
import AppLayout from '../components/AppLayout'
import EmptyState from '../components/EmptyState'
import ErrorBanner from '../components/ErrorBanner'
import LoadingSpinner from '../components/LoadingSpinner'

const PAGE_SIZE = 10

export default function HistoryPage() {
  const [tab, setTab] = useState('scans')
  const [offset, setOffset] = useState(0)
  const [data, setData] = useState({ items: [], total: 0 })
  const [cookingHistory, setCookingHistory] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    let active = true
    setLoading(true)
    setError('')

    if (tab === 'cooking') {
      fetchCookingHistory()
        .then((res) => {
          if (active) setCookingHistory(res || [])
        })
        .catch((err) => {
          if (active) setError(extractApiError(err, 'Failed to load cooking history.'))
        })
        .finally(() => {
          if (active) setLoading(false)
        })
      return () => {
        active = false
      }
    }

    const fetcher = tab === 'scans' ? fetchMyScans : fetchMyRatings
    fetcher({ offset, limit: PAGE_SIZE })
      .then((res) => {
        if (active) setData(res)
      })
      .catch((err) => {
        if (active) setError(extractApiError(err, 'Failed to load history.'))
      })
      .finally(() => {
        if (active) setLoading(false)
      })

    return () => {
      active = false
    }
  }, [tab, offset])

  function switchTab(nextTab) {
    setTab(nextTab)
    setOffset(0)
  }

  return (
    <AppLayout
      title="Scan & Cooking History"
      subtitle="Paginated private log of your refrigerator scans, Cook-Along sessions, and ratings."
    >
      <div className="mb-6 flex flex-wrap gap-2.5">
        <button
          type="button"
          onClick={() => switchTab('scans')}
          className={`rounded-full px-5 py-2 text-xs font-semibold uppercase tracking-[0.12em] transition ${
            tab === 'scans'
              ? 'bg-[#A31C1B] text-white shadow-crimson'
              : 'border border-white/15 bg-[#171717] text-[#B0B0B0] hover:border-white/35 hover:text-white'
          }`}
        >
          Refrigerator Scans
        </button>
        <button
          type="button"
          onClick={() => switchTab('cooking')}
          className={`rounded-full px-5 py-2 text-xs font-semibold uppercase tracking-[0.12em] transition ${
            tab === 'cooking'
              ? 'bg-[#A31C1B] text-white shadow-crimson'
              : 'border border-white/15 bg-[#171717] text-[#B0B0B0] hover:border-white/35 hover:text-white'
          }`}
        >
          Cooking Sessions
        </button>
        <button
          type="button"
          onClick={() => switchTab('ratings')}
          className={`rounded-full px-5 py-2 text-xs font-semibold uppercase tracking-[0.12em] transition ${
            tab === 'ratings'
              ? 'bg-[#A31C1B] text-white shadow-crimson'
              : 'border border-white/15 bg-[#171717] text-[#B0B0B0] hover:border-white/35 hover:text-white'
          }`}
        >
          Recipe Ratings
        </button>
      </div>

      {error && (
        <div className="mb-4">
          <ErrorBanner message={error} />
        </div>
      )}

      {loading ? (
        <LoadingSpinner label="Loading your history..." />
      ) : tab === 'cooking' ? (
        cookingHistory.length === 0 ? (
          <EmptyState
            icon={ChefHat}
            title="No cooking sessions yet"
            description="Start Cook-Along on any recipe to track cooking steps and timers."
            actionLabel="Browse Recipes"
            actionTo="/recipes"
          />
        ) : (
          <div className="overflow-hidden rounded-2xl border border-white/10 bg-[#171717] shadow-luxury">
            <ul className="divide-y divide-white/10">
              {cookingHistory.map((item) => (
                <li
                  key={item.activity_id}
                  className="flex flex-wrap items-center justify-between gap-4 px-6 py-4 transition hover:bg-white/[0.02]"
                >
                  <div>
                    <p className="font-display text-lg font-semibold text-white">
                      {item.recipe_name}
                    </p>
                    <p className="mt-0.5 text-xs text-[#B0B0B0]">
                      Status:{' '}
                      <span
                        className={`font-medium capitalize ${
                          item.activity_type === 'cook_along_completed'
                            ? 'text-[#4ADE80]'
                            : 'text-[#F28B8A]'
                        }`}
                      >
                        {item.activity_type.replaceAll('_', ' ')}
                      </span>{' '}
                      · {new Date(item.updated_at).toLocaleString()}
                    </p>
                  </div>
                  <Link
                    to={`/cook-along/${item.recipe_id}`}
                    className="rounded-full border border-white/15 bg-[#06110C] px-4 py-1.5 text-xs font-semibold uppercase tracking-[0.1em] text-white transition hover:border-[#A31C1B] hover:bg-[#A31C1B]"
                  >
                    {item.activity_type === 'cook_along_completed'
                      ? 'Cook Again'
                      : 'Resume'}
                  </Link>
                </li>
              ))}
            </ul>
          </div>
        )
      ) : data.items.length === 0 ? (
        tab === 'scans' ? (
          <EmptyState
            icon={Camera}
            title="No scans recorded"
            description="Your refrigerator scans will appear here once you upload or capture an image."
            actionLabel="Go to Scanner"
            actionTo="/scanner"
          />
        ) : (
          <EmptyState
            icon={Star}
            title="No ratings recorded"
            description="Rate recipes from 1 to 5 stars after exploring or cooking to personalize future rankings."
            actionLabel="Browse Recipes"
            actionTo="/recipes"
          />
        )
      ) : (
        <div className="overflow-hidden rounded-2xl border border-white/10 bg-[#171717] shadow-luxury">
          <ul className="divide-y divide-white/10">
            {tab === 'scans'
              ? data.items.map((scan) => (
                  <li
                    key={scan.id}
                    className="flex flex-wrap items-center justify-between gap-4 px-6 py-4 transition hover:bg-white/[0.02]"
                  >
                    <div>
                      <p className="font-display text-lg font-semibold text-white">
                        Scan #{scan.id} —{' '}
                        <span className="font-mono text-sm text-[#B0B0B0]">
                          {scan.image_format} ({scan.image_width}×{scan.image_height})
                        </span>
                      </p>
                      <p className="mt-0.5 text-xs text-[#B0B0B0]">
                        {new Date(scan.created_at).toLocaleString()} · Status:{' '}
                        <span className="text-white">{scan.status}</span>
                      </p>
                    </div>
                    <Link
                      to={`/scans/${scan.id}`}
                      className="rounded-full border border-white/15 bg-[#06110C] px-4 py-1.5 text-xs font-semibold uppercase tracking-[0.1em] text-white transition hover:border-[#A31C1B] hover:bg-[#A31C1B]"
                    >
                      Open Scan
                    </Link>
                  </li>
                ))
              : data.items.map((item) => (
                  <li
                    key={item.id}
                    className="flex flex-wrap items-center justify-between gap-4 px-6 py-4 transition hover:bg-white/[0.02]"
                  >
                    <div>
                      <p className="font-display text-lg font-semibold text-white">
                        Recipe: {item.recipe_id}{' '}
                        {item.rating != null && (
                          <span className="ml-1 font-mono text-sm text-[#F28B8A]">
                            · {item.rating}/5 ★
                          </span>
                        )}
                      </p>
                      {item.review_text && (
                        <p className="mt-1 text-xs text-[#B0B0B0]">{item.review_text}</p>
                      )}
                      <p className="mt-1 text-xs text-white/40">
                        Updated {new Date(item.updated_at).toLocaleString()}
                      </p>
                    </div>
                    <Link
                      to={`/recipes/${item.recipe_id}`}
                      className="rounded-full border border-white/15 bg-[#06110C] px-4 py-1.5 text-xs font-semibold uppercase tracking-[0.1em] text-white transition hover:border-[#A31C1B] hover:bg-[#A31C1B]"
                    >
                      View Recipe
                    </Link>
                  </li>
                ))}
          </ul>

          <div className="flex items-center justify-between border-t border-white/10 bg-[#06110C] px-6 py-3.5 text-xs text-[#B0B0B0]">
            <span>
              Showing <span className="font-semibold text-white">{offset + 1}</span>–
              <span className="font-semibold text-white">
                {Math.min(offset + PAGE_SIZE, data.total)}
              </span>{' '}
              of <span className="font-semibold text-white">{data.total}</span>
            </span>
            <div className="flex gap-2">
              <button
                type="button"
                disabled={offset === 0}
                onClick={() => setOffset((o) => Math.max(0, o - PAGE_SIZE))}
                className="rounded-full border border-white/15 bg-[#171717] px-4 py-1.5 text-xs font-semibold uppercase tracking-[0.1em] text-white transition hover:border-white/35 disabled:opacity-35"
              >
                Previous
              </button>
              <button
                type="button"
                disabled={offset + PAGE_SIZE >= data.total}
                onClick={() => setOffset((o) => o + PAGE_SIZE)}
                className="rounded-full border border-white/15 bg-[#171717] px-4 py-1.5 text-xs font-semibold uppercase tracking-[0.1em] text-white transition hover:border-white/35 disabled:opacity-35"
              >
                Next
              </button>
            </div>
          </div>
        </div>
      )}
    </AppLayout>
  )
}
