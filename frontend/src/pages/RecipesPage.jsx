import { useEffect, useState } from 'react'
import { CheckCheck, Filter, Loader2, Search, UtensilsCrossed, X } from 'lucide-react'
import { Link, useSearchParams } from 'react-router-dom'
import { extractApiError } from '../api/client'
import { confirmScanIngredients } from '../api/inventoryApi'
import {
  fetchPersonalizedRecommendations,
  semanticSearchRecipes,
} from '../api/recipeApi'
import { fetchScanDetail } from '../api/scanApi'
import { fetchMyScans } from '../api/userApi'
import AppLayout from '../components/AppLayout'
import EmptyState from '../components/EmptyState'
import ErrorBanner from '../components/ErrorBanner'
import LoadingSpinner from '../components/LoadingSpinner'
import RecipeCard from '../components/RecipeCard'
import { useAuth } from '../hooks/useAuth'

const DIETARY_TAGS = [
  'vegetarian',
  'vegan',
  'gluten-free',
  'dairy-free',
  'high-protein',
  'low-sugar',
]

const CUISINES = [
  '',
  'Indian',
  'Italian',
  'Mexican',
  'Mediterranean',
  'East Asian',
  'American',
  'French',
  'Middle Eastern',
  'International',
]

export default function RecipesPage() {
  const { user } = useAuth()
  const [searchParams] = useSearchParams()
  const scanIdParam = searchParams.get('scanId')
  const urlScanId = scanIdParam ? Number(scanIdParam) : null

  const [recentScans, setRecentScans] = useState([])
  const [selectedScanId, setSelectedScanId] = useState(urlScanId)
  const [scansResolved, setScansResolved] = useState(Boolean(urlScanId))
  const [activeScanDetail, setActiveScanDetail] = useState(null)
  const [confirmingScan, setConfirmingScan] = useState(false)
  const [refreshTick, setRefreshTick] = useState(0)

  const [semanticInput, setSemanticInput] = useState('')
  const [activeQuery, setActiveQuery] = useState('')
  const [semanticHits, setSemanticHits] = useState(null)

  const [dietaryFilters, setDietaryFilters] = useState(
    () => user?.dietary_preferences || []
  )
  const [cuisine, setCuisine] = useState('')
  const [statusFilter, setStatusFilter] = useState('')
  const [maxTime, setMaxTime] = useState('')
  const [includePantry, setIncludePantry] = useState(true)
  const [offset, setOffset] = useState(0)

  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    if (urlScanId) {
      setSelectedScanId(urlScanId)
      setScansResolved(true)
    }
  }, [urlScanId])

  useEffect(() => {
    let active = true
    fetchMyScans({ offset: 0, limit: 15 })
      .then((res) => {
        if (!active) return
        const items = res?.items || []
        setRecentScans(items)
        if (!urlScanId && items.length > 0) {
          setSelectedScanId((prev) => (prev === undefined || prev === null ? items[0].id : prev))
        }
      })
      .catch(() => {})
      .finally(() => {
        if (active) setScansResolved(true)
      })
    return () => {
      active = false
    }
  }, [urlScanId])

  useEffect(() => {
    if (!selectedScanId) {
      setActiveScanDetail(null)
      return
    }
    let active = true
    fetchScanDetail(selectedScanId)
      .then((detail) => {
        if (active) setActiveScanDetail(detail)
      })
      .catch(() => {
        if (active) setActiveScanDetail(null)
      })
    return () => {
      active = false
    }
  }, [selectedScanId, refreshTick])

  useEffect(() => {
    if (activeQuery || !scansResolved) return
    let active = true
    setLoading(true)
    setError('')

    fetchPersonalizedRecommendations({
      scan_id: selectedScanId || null,
      include_pantry: includePantry,
      dietary_filters: dietaryFilters,
      cuisine: cuisine || null,
      max_total_time: maxTime ? Number(maxTime) : null,
      match_status_filter: statusFilter || null,
      offset,
      limit: 18,
    })
      .then((data) => {
        if (active) {
          setResult(data)
          setSemanticHits(null)
        }
      })
      .catch((err) => {
        if (active) setError(extractApiError(err, 'Failed to match recipes.'))
      })
      .finally(() => {
        if (active) setLoading(false)
      })

    return () => {
      active = false
    }
  }, [
    activeQuery,
    scansResolved,
    selectedScanId,
    includePantry,
    dietaryFilters,
    cuisine,
    statusFilter,
    maxTime,
    offset,
    refreshTick,
  ])

  const scanIngredients = activeScanDetail?.ingredients || []
  const recognizedPending = scanIngredients.filter(
    (item) => !item.is_confirmed && !item.is_uncertain
  )
  const recognizedPendingNames = Array.from(
    new Set(recognizedPending.map((item) => item.name))
  )

  async function handleConfirmScanDetections() {
    if (!selectedScanId || recognizedPending.length === 0) return
    setConfirmingScan(true)
    setError('')
    try {
      await confirmScanIngredients(
        selectedScanId,
        recognizedPending.map((item) => item.id)
      )
      setRefreshTick((t) => t + 1)
    } catch (err) {
      setError(extractApiError(err, 'Failed to confirm detected ingredients.'))
    } finally {
      setConfirmingScan(false)
    }
  }

  useEffect(() => {
    if (!activeQuery) return
    let active = true
    setLoading(true)
    setError('')

    semanticSearchRecipes({
      q: activeQuery,
      dietary: dietaryFilters,
      cuisine: cuisine || undefined,
      top_k: 18,
    })
      .then((data) => {
        if (active) setSemanticHits(data)
      })
      .catch((err) => {
        if (active) setError(extractApiError(err, 'Semantic search failed.'))
      })
      .finally(() => {
        if (active) setLoading(false)
      })

    return () => {
      active = false
    }
  }, [activeQuery, dietaryFilters, cuisine])

  function toggleDietary(tag) {
    setOffset(0)
    setDietaryFilters((prev) =>
      prev.includes(tag) ? prev.filter((item) => item !== tag) : [...prev, tag]
    )
  }

  function handleSearchSubmit(e) {
    e.preventDefault()
    setOffset(0)
    setActiveQuery(semanticInput.trim())
  }

  function clearFilters() {
    setOffset(0)
    setSemanticInput('')
    setActiveQuery('')
    setSemanticHits(null)
    setDietaryFilters([])
    setCuisine('')
    setStatusFilter('')
    setMaxTime('')
  }

  const hasActiveFilters = Boolean(
    activeQuery || dietaryFilters.length || cuisine || statusFilter || maxTime
  )

  return (
    <AppLayout
      title="Recipe Recommendations"
      subtitle={
        selectedScanId
          ? `Matched against ingredients from Scan #${selectedScanId}.`
          : 'Browse ingredient-matched recipes or search by dish, craving, or cuisine.'
      }
    >
      {selectedScanId && recognizedPending.length > 0 && (
        <div className="mb-6 flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-[#A31C1B]/50 bg-[#171717] px-5 py-4 shadow-luxury">
          <div>
            <p className="eyebrow-label text-[#F28B8A]">
              Pending Scan #{selectedScanId} Detections
            </p>
            <p className="mt-1 text-sm text-white">
              Detected in fridge photo:{' '}
              <span className="font-semibold capitalize text-[#4ADE80]">
                {recognizedPendingNames.join(', ')}
              </span>
              . Confirm these ingredients to activate matching recipes from this image.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Link
              to={`/scans/${selectedScanId}`}
              className="rounded-full border border-white/15 bg-[#06110C] px-4 py-2 text-xs font-semibold uppercase tracking-[0.12em] text-[#B0B0B0] transition hover:border-white/35 hover:text-white"
            >
              Inspect Boxes
            </Link>
            <button
              type="button"
              disabled={confirmingScan}
              onClick={handleConfirmScanDetections}
              className="inline-flex items-center gap-1.5 rounded-full bg-[#A31C1B] px-5 py-2 text-xs font-semibold uppercase tracking-[0.12em] text-white shadow-crimson transition hover:bg-[#BE2322] disabled:opacity-50"
            >
              {confirmingScan ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <CheckCheck className="h-3.5 w-3.5" />
              )}
              Confirm &amp; Match Recipes ({recognizedPending.length})
            </button>
          </div>
        </div>
      )}

      <section className="mb-8 rounded-2xl border border-white/10 bg-[#171717] p-6 shadow-luxury">
        <form onSubmit={handleSearchSubmit} className="mb-5 flex flex-wrap gap-3">
          <div className="relative flex-1 min-w-[240px]">
            <Search className="pointer-events-none absolute left-4 top-3 h-4 w-4 text-[#B0B0B0]" />
            <input
              type="text"
              value={semanticInput}
              onChange={(e) => setSemanticInput(e.target.value)}
              placeholder='Search recipes (e.g., "spicy Indian spinach curry", "quick high-protein breakfast")'
              className="w-full rounded-full border border-white/15 bg-[#06110C] py-2.5 pl-11 pr-10 text-sm text-white placeholder:text-white/35 outline-none transition focus:border-[#A31C1B] focus:ring-2 focus:ring-[#A31C1B]/30"
            />
            {activeQuery && (
              <button
                type="button"
                onClick={() => {
                  setSemanticInput('')
                  setActiveQuery('')
                }}
                aria-label="Clear search"
                className="absolute right-3.5 top-3 text-[#B0B0B0] transition hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            )}
          </div>
          <button
            type="submit"
            className="rounded-full bg-[#A31C1B] px-6 py-2.5 text-xs font-semibold uppercase tracking-[0.14em] text-white shadow-crimson transition hover:bg-[#BE2322]"
          >
            Smart Search
          </button>
        </form>

        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-[0.14em] text-white">
              <Filter className="h-4 w-4 text-[#A31C1B]" />
              <span>Dietary &amp; Kitchen Filters</span>
            </div>
            {hasActiveFilters && (
              <button
                type="button"
                onClick={clearFilters}
                className="rounded-full border border-white/15 bg-[#06110C] px-3 py-1 text-[11px] font-semibold uppercase tracking-wider text-[#B0B0B0] transition hover:border-[#A31C1B] hover:text-white"
              >
                Reset
              </button>
            )}
          </div>
          {!activeQuery && result?.used_ingredients?.length > 0 && (
            <p className="text-xs text-[#B0B0B0]">
              Confirmed inventory ({result.used_ingredients.length}):{' '}
              <span className="font-medium capitalize text-white">
                {result.used_ingredients.join(', ')}
              </span>
            </p>
          )}
          {activeQuery && semanticHits && (
            <p className="text-xs text-[#B0B0B0]">
              Found <span className="font-semibold text-white">{semanticHits.items?.length || 0}</span>{' '}
              smart recipe matches
            </p>
          )}
        </div>

        <div className="mt-4 flex flex-wrap gap-2">
          {DIETARY_TAGS.map((tag) => {
            const active = dietaryFilters.includes(tag)
            return (
              <button
                key={tag}
                type="button"
                onClick={() => toggleDietary(tag)}
                className={`rounded-full border px-3.5 py-1.5 text-xs font-semibold capitalize transition ${
                  active
                    ? 'border-[#A31C1B] bg-[#A31C1B] text-white shadow-crimson'
                    : 'border-white/15 bg-[#06110C] text-[#B0B0B0] hover:border-white/35 hover:text-white'
                }`}
              >
                {tag}
              </button>
            )
          })}
        </div>

        <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
          {recentScans.length > 0 && (
            <select
              aria-label="Source Refrigerator Scan"
              value={selectedScanId || ''}
              onChange={(e) => {
                setOffset(0)
                setSelectedScanId(e.target.value ? Number(e.target.value) : null)
              }}
              className="rounded-xl border border-white/15 bg-[#06110C] px-3.5 py-2.5 text-xs font-medium text-white outline-none focus:border-[#A31C1B]"
            >
              <option value="" className="bg-[#171717] text-white">
                Pantry Only (No Scan)
              </option>
              {recentScans.map((s) => (
                <option key={s.id} value={s.id} className="bg-[#171717] text-white">
                  Scan #{s.id} ({new Date(s.created_at).toLocaleDateString()})
                </option>
              ))}
            </select>
          )}

          <select
            value={cuisine}
            onChange={(e) => {
              setOffset(0)
              setCuisine(e.target.value)
            }}
            className="rounded-xl border border-white/15 bg-[#06110C] px-3.5 py-2.5 text-xs font-medium text-white outline-none focus:border-[#A31C1B]"
          >
            {CUISINES.map((c) => (
              <option key={c || 'all'} value={c} className="bg-[#171717] text-white">
                {c ? `${c} Cuisine` : 'All Cuisines'}
              </option>
            ))}
          </select>

          {!activeQuery && (
            <>
              <select
                value={statusFilter}
                onChange={(e) => {
                  setOffset(0)
                  setStatusFilter(e.target.value)
                }}
                className="rounded-xl border border-white/15 bg-[#06110C] px-3.5 py-2.5 text-xs font-medium text-white outline-none focus:border-[#A31C1B]"
              >
                <option value="" className="bg-[#171717] text-white">
                  All Readiness Levels
                </option>
                <option value="CAN_MAKE_NOW" className="bg-[#171717] text-white">
                  Can Make Now
                </option>
                <option value="ALTERNATIVE_RECIPE" className="bg-[#171717] text-white">
                  Substitution Ready
                </option>
                <option value="ALMOST_READY" className="bg-[#171717] text-white">
                  Almost Ready
                </option>
              </select>

              <input
                type="number"
                min={5}
                max={180}
                placeholder="Max total time (min)"
                value={maxTime}
                onChange={(e) => {
                  setOffset(0)
                  setMaxTime(e.target.value)
                }}
                className="rounded-xl border border-white/15 bg-[#06110C] px-3.5 py-2.5 text-xs text-white placeholder:text-white/35 outline-none focus:border-[#A31C1B]"
              />

              <label className="flex cursor-pointer items-center gap-2.5 rounded-xl border border-white/15 bg-[#06110C] px-3.5 py-2.5 text-xs font-medium text-[#B0B0B0] hover:border-white/30 hover:text-white">
                <input
                  type="checkbox"
                  checked={includePantry}
                  onChange={(e) => {
                    setOffset(0)
                    setIncludePantry(e.target.checked)
                  }}
                  className="h-4 w-4 accent-[#A31C1B]"
                />
                Include Pantry Staples
              </label>
            </>
          )}
        </div>

        {!activeQuery && result?.counts_by_status && (
          <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-white/10 pt-4 text-xs">
            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                onClick={() => {
                  setOffset(0)
                  setStatusFilter((prev) => (prev === 'CAN_MAKE_NOW' ? '' : 'CAN_MAKE_NOW'))
                }}
                className={`rounded-full border px-3 py-1 font-semibold transition ${
                  statusFilter === 'CAN_MAKE_NOW'
                    ? 'border-[#1E8E5A] bg-[#1E8E5A] text-white'
                    : 'border-[#1E8E5A]/45 bg-[#1E8E5A]/15 text-[#4ADE80] hover:bg-[#1E8E5A]/25'
                }`}
              >
                Can Make Now: {result.counts_by_status.CAN_MAKE_NOW || 0}
              </button>
              <button
                type="button"
                onClick={() => {
                  setOffset(0)
                  setStatusFilter((prev) =>
                    prev === 'ALTERNATIVE_RECIPE' ? '' : 'ALTERNATIVE_RECIPE'
                  )
                }}
                className={`rounded-full border px-3 py-1 font-semibold transition ${
                  statusFilter === 'ALTERNATIVE_RECIPE'
                    ? 'border-white bg-white text-[#06110C]'
                    : 'border-white/15 bg-white/5 text-white hover:bg-white/15'
                }`}
              >
                Substitution Ready: {result.counts_by_status.ALTERNATIVE_RECIPE || 0}
              </button>
              <button
                type="button"
                onClick={() => {
                  setOffset(0)
                  setStatusFilter((prev) => (prev === 'ALMOST_READY' ? '' : 'ALMOST_READY'))
                }}
                className={`rounded-full border px-3 py-1 font-semibold transition ${
                  statusFilter === 'ALMOST_READY'
                    ? 'border-[#A31C1B] bg-[#A31C1B] text-white'
                    : 'border-[#A31C1B]/45 bg-[#A31C1B]/15 text-[#F28B8A] hover:bg-[#A31C1B]/25'
                }`}
              >
                Almost Ready: {result.counts_by_status.ALMOST_READY || 0}
              </button>
            </div>
            <span className="inline-flex items-center gap-2 rounded-full border border-white/15 bg-[#06110C] px-3.5 py-1 font-medium text-[#B0B0B0]">
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  result.personalization_mode === 'personalized'
                    ? 'bg-[#22c55e]'
                    : 'bg-[#A31C1B]'
                }`}
              />
              {result.personalization_mode === 'personalized'
                ? `Personalized Ranking (${result.history_signals_count} history signals)`
                : 'Cold-Start Baseline (rate 2+ recipes to personalize)'}
            </span>
          </div>
        )}
      </section>

      {error && (
        <div className="mb-4">
          <ErrorBanner message={error} />
        </div>
      )}

      {loading ? (
        <LoadingSpinner
          label={
            activeQuery
              ? 'Finding best recipe matches...'
              : 'Matching recipes against your confirmed inventory...'
          }
        />
      ) : activeQuery ? (
        semanticHits?.items?.length ? (
          <div className="grid gap-6 sm:grid-cols-2 lg:grid-cols-3">
            {semanticHits.items.map((hit) => (
              <RecipeCard
                key={hit.recipe.id}
                recipe={hit.recipe}
                recommendationReason={`${Math.round(hit.similarity_score * 100)}% relevance match`}
                scanId={selectedScanId}
              />
            ))}
          </div>
        ) : (
          <EmptyState
            icon={UtensilsCrossed}
            title="No semantic matches found"
            description="Try broader keywords or clear dietary filters."
          />
        )
      ) : !result?.items?.length ? (
        <EmptyState
          icon={UtensilsCrossed}
          title="No recipes matched those filters"
          description="Try clearing a dietary filter or increasing the maximum cooking time."
        />
      ) : (
        <>
          <div className="grid gap-6 sm:grid-cols-2 lg:grid-cols-3">
            {result.items.map((item) => (
              <RecipeCard
                key={item.match.recipe.id}
                recipe={item.match.recipe}
                matchStatus={item.match.match_status}
                coveragePercent={item.match.coverage_percent}
                missingIngredients={item.match.missing_ingredients}
                recommendationReason={item.recommendation_reason}
                scanId={selectedScanId}
              />
            ))}
          </div>

          <div className="mt-10 flex items-center justify-between border-t border-white/10 pt-5 text-xs text-[#B0B0B0]">
            <span>
              Showing <span className="font-semibold text-white">{offset + 1}</span>–
              <span className="font-semibold text-white">
                {Math.min(offset + 18, result.total)}
              </span>{' '}
              of <span className="font-semibold text-white">{result.total}</span> recipes
            </span>
            <div className="flex gap-2">
              <button
                type="button"
                disabled={offset === 0}
                onClick={() => setOffset((o) => Math.max(0, o - 18))}
                className="rounded-full border border-white/15 bg-[#171717] px-4 py-2 text-xs font-semibold uppercase tracking-[0.12em] text-white transition hover:border-white/35 disabled:cursor-not-allowed disabled:opacity-35"
              >
                Previous
              </button>
              <button
                type="button"
                disabled={offset + 18 >= result.total}
                onClick={() => setOffset((o) => o + 18)}
                className="rounded-full border border-white/15 bg-[#171717] px-4 py-2 text-xs font-semibold uppercase tracking-[0.12em] text-white transition hover:border-white/35 disabled:cursor-not-allowed disabled:opacity-35"
              >
                Next
              </button>
            </div>
          </div>
        </>
      )}
    </AppLayout>
  )
}
