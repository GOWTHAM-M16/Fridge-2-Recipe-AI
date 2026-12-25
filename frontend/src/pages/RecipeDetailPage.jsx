import { useEffect, useState } from 'react'
import { CheckCircle2, ChefHat, Clock, Play, AlertTriangle } from 'lucide-react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import { extractApiError } from '../api/client'
import {
  fetchRecipeDetail,
  fetchSimilarRecipes,
  fetchSingleRecipeMatch,
  recordRecipeView,
} from '../api/recipeApi'
import AppLayout from '../components/AppLayout'
import CookingAssistantPanel from '../components/CookingAssistantPanel'
import EmptyState from '../components/EmptyState'
import ErrorBanner from '../components/ErrorBanner'
import LoadingSpinner from '../components/LoadingSpinner'
import RecipeCard from '../components/RecipeCard'
import StarRatingPanel from '../components/StarRatingPanel'
import { getRecipeFallbackSvg, getRecipePhotoUrl } from '../utils/recipeImages'

export default function RecipeDetailPage() {
  const { recipeId } = useParams()
  const [searchParams] = useSearchParams()
  const scanIdParam = searchParams.get('scanId')
  const scanId = scanIdParam ? Number(scanIdParam) : null

  const [recipe, setRecipe] = useState(null)
  const [matchInfo, setMatchInfo] = useState(null)
  const [similar, setSimilar] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [heroStage, setHeroStage] = useState(0)

  useEffect(() => {
    setHeroStage(0)
    let active = true
    setLoading(true)
    setError('')

    Promise.all([
      fetchRecipeDetail(recipeId),
      fetchSingleRecipeMatch(recipeId, scanId).catch(() => null),
      fetchSimilarRecipes(recipeId, 3).catch(() => ({ items: [] })),
    ])
      .then(([detail, match, sim]) => {
        if (active) {
          setRecipe(detail)
          setMatchInfo(match)
          setSimilar(sim?.items || [])
          recordRecipeView(recipeId).catch(() => {})
        }
      })
      .catch((err) => {
        if (active) setError(extractApiError(err, 'Failed to load recipe details.'))
      })
      .finally(() => {
        if (active) setLoading(false)
      })

    return () => {
      active = false
    }
  }, [recipeId, scanId])

  const heroImageUrl = recipe ? getRecipePhotoUrl(recipe) : ''
  const heroFallbackUrl = recipe ? getRecipeFallbackSvg(recipe) : ''
  const activeHeroSrc =
    heroStage === 0 ? heroImageUrl : heroStage === 1 ? heroFallbackUrl : ''

  return (
    <AppLayout
      title={recipe?.name || `Recipe ${recipeId}`}
      subtitle={recipe?.description || ''}
      actions={
        recipe && (
          <Link
            to={`/cook-along/${recipe.id}${scanId ? `?scanId=${scanId}` : ''}`}
            className="inline-flex items-center gap-2 rounded-full bg-[#A31C1B] px-5 py-2.5 text-xs font-semibold uppercase tracking-[0.14em] text-white shadow-crimson transition hover:bg-[#BE2322]"
          >
            <Play className="h-3.5 w-3.5" />
            Start Cook-Along
          </Link>
        )
      }
    >
      {error && (
        <div className="mb-4">
          <ErrorBanner message={error} />
        </div>
      )}

      {loading ? (
        <LoadingSpinner label="Loading recipe..." />
      ) : !recipe ? (
        <EmptyState
          icon={ChefHat}
          title="Recipe unavailable"
          description="We could not find or load this recipe right now."
          actionLabel="Back to Recipes"
          actionTo={scanId ? `/recipes?scanId=${scanId}` : '/recipes'}
        />
      ) : (
        <>
          <div className="grid gap-8 lg:grid-cols-12">
            <div className="space-y-6 lg:col-span-8">
              <div className="overflow-hidden rounded-2xl border border-white/10 bg-[#171717] shadow-luxury">
                <div className="relative h-72 w-full overflow-hidden bg-[#06110C]">
                  {activeHeroSrc ? (
                    <img
                      src={activeHeroSrc}
                      alt={recipe.name}
                      onError={() => {
                        if (heroStage === 0 && heroFallbackUrl && heroFallbackUrl !== heroImageUrl) {
                          setHeroStage(1)
                        } else {
                          setHeroStage(2)
                        }
                      }}
                      className="h-full w-full object-cover"
                    />
                  ) : (
                    <div className="flex h-full w-full items-center justify-center text-[#B0B0B0]/50">
                      <ChefHat className="h-14 w-14 text-[#A31C1B]" />
                    </div>
                  )}
                  <div className="pointer-events-none absolute inset-0 bg-gradient-to-t from-[#171717] via-[#171717]/40 to-transparent" />
                  <div className="absolute bottom-4 left-6 right-6">
                    <p className="eyebrow-label text-[#B0B0B0]">
                      {recipe.cuisine} · {recipe.category}
                    </p>
                    <h2 className="mt-1 font-display text-3xl font-bold text-white">
                      {recipe.name}
                    </h2>
                  </div>
                </div>
                <div className="p-6">
                  <div className="flex flex-wrap items-center gap-2.5 text-xs text-[#B0B0B0]">
                    <span className="inline-flex items-center gap-1.5 rounded-full border border-white/15 bg-[#06110C] px-3 py-1 font-semibold text-white">
                      <Clock className="h-3.5 w-3.5 text-[#A31C1B]" />
                      Prep {recipe.prep_time_minutes}m · Cook {recipe.cook_time_minutes}m
                    </span>
                    <span className="rounded-full border border-white/15 bg-[#06110C] px-3 py-1 capitalize">
                      {recipe.difficulty}
                    </span>
                    <span className="rounded-full border border-white/15 bg-[#06110C] px-3 py-1">
                      {recipe.cuisine} · {recipe.category}
                    </span>
                  </div>

                  {recipe.dietary_tags.length > 0 && (
                    <div className="mt-3.5 flex flex-wrap gap-2">
                      {recipe.dietary_tags.map((tag) => (
                        <span
                          key={tag}
                          className="rounded-full border border-[#A31C1B]/40 bg-[#A31C1B]/15 px-3 py-1 text-xs font-semibold capitalize text-[#F28B8A]"
                        >
                          {tag}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              </div>

              {matchInfo && (
                <div className="rounded-2xl border border-white/10 bg-[#171717] p-6 shadow-luxury">
                  <div className="flex items-center gap-2.5">
                    {matchInfo.is_fully_cookable ? (
                      <CheckCircle2 className="h-5 w-5 text-[#22c55e]" />
                    ) : (
                      <AlertTriangle className="h-5 w-5 text-[#A31C1B]" />
                    )}
                    <h2 className="font-display text-2xl font-semibold text-white">
                      {matchInfo.match_status.replaceAll('_', ' ')} (
                      {Math.round(matchInfo.coverage_percent)}% match)
                    </h2>
                  </div>
                  <p className="mt-1.5 text-sm text-[#B0B0B0]">
                    {matchInfo.recommendation_reason}
                  </p>

                  {matchInfo.missing_ingredients.length > 0 && (
                    <p className="mt-3 rounded-xl border border-[#A31C1B]/35 bg-[#A31C1B]/10 px-3.5 py-2 text-xs text-[#F28B8A]">
                      <span className="font-semibold text-white">Missing required:</span>{' '}
                      {matchInfo.missing_ingredients.join(', ')}
                    </p>
                  )}

                  {matchInfo.substitutions_available.length > 0 && (
                    <ul className="mt-3 space-y-1 rounded-xl border border-white/10 bg-[#06110C] px-3.5 py-2.5 text-xs text-[#B0B0B0]">
                      {matchInfo.substitutions_available.map((sub) => (
                        <li key={sub.missing_ingredient}>
                          Substitute{' '}
                          <span className="font-semibold text-white">
                            {sub.missing_ingredient}
                          </span>{' '}
                          with{' '}
                          <span className="font-semibold text-[#4ADE80]">
                            {sub.substitute_with}
                          </span>
                        </li>
                      ))}
                    </ul>
                  )}
                </div>
              )}

              <div className="rounded-2xl border border-white/10 bg-[#171717] p-6 shadow-luxury">
                <p className="eyebrow-label text-[#B0B0B0]">Culinary Sequence</p>
                <h2 className="mt-1 font-display text-2xl font-semibold text-white">
                  Instructions
                </h2>
                <ol className="mt-5 space-y-4">
                  {recipe.instructions.map((step, index) => (
                    <li key={index} className="flex gap-3.5 text-sm text-[#B0B0B0]">
                      <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full border border-[#A31C1B]/50 bg-[#A31C1B]/20 font-mono text-xs font-bold text-white">
                        {index + 1}
                      </span>
                      <span className="leading-relaxed text-white/90">{step}</span>
                    </li>
                  ))}
                </ol>
              </div>

              <CookingAssistantPanel recipeId={recipe.id} scanId={scanId} />
              <StarRatingPanel recipeId={recipe.id} />
            </div>

            <aside className="space-y-6 lg:col-span-4">
              <div className="rounded-2xl border border-white/10 bg-[#171717] p-6 shadow-luxury">
                <p className="eyebrow-label text-[#B0B0B0]">Mise en Place</p>
                <h2 className="mt-1 font-display text-2xl font-semibold text-white">
                  Ingredients
                </h2>
                <ul className="mt-4 space-y-2.5 text-sm">
                  {recipe.ingredients.map((item, idx) => (
                    <li
                      key={`${item.name}-${idx}`}
                      className="flex items-start justify-between gap-2 border-b border-white/10 pb-2.5 last:border-0"
                    >
                      <span className="capitalize text-white">
                        {item.name}
                        {item.optional && (
                          <span className="ml-1.5 text-xs text-[#B0B0B0]">(optional)</span>
                        )}
                      </span>
                      <span className="shrink-0 font-mono text-xs font-medium text-[#B0B0B0]">
                        {item.quantity} {item.unit}
                      </span>
                    </li>
                  ))}
                </ul>
              </div>

              <div className="rounded-2xl border border-white/10 bg-[#171717] p-6 shadow-luxury">
                <p className="eyebrow-label text-[#B0B0B0]">Nutritional Telemetry</p>
                <h2 className="mt-1 font-display text-xl font-semibold text-white">
                  Nutrition Information
                </h2>
                {recipe.nutrition_status === 'available' && recipe.nutrition ? (
                  <dl className="mt-4 grid grid-cols-2 gap-3 text-xs">
                    {Object.entries(recipe.nutrition).map(([k, v]) => (
                      <div
                        key={k}
                        className="rounded-xl border border-white/10 bg-[#06110C] p-3"
                      >
                        <dt className="capitalize text-[#B0B0B0]">{k}</dt>
                        <dd className="mt-0.5 font-mono text-sm font-semibold text-white">
                          {String(v)}
                        </dd>
                      </div>
                    ))}
                  </dl>
                ) : (
                  <p className="mt-2.5 text-xs leading-relaxed text-[#B0B0B0]">
                    Nutrition data unavailable for this recipe in the curated dataset.
                  </p>
                )}
              </div>
            </aside>
          </div>

          {similar.length > 0 && (
            <section className="mt-12 border-t border-white/10 pt-8">
              <p className="eyebrow-label text-[#B0B0B0]">Culinary Pairings</p>
              <h2 className="mt-1 mb-5 font-display text-2xl font-semibold text-white">
                Similar Recipes You Might Enjoy
              </h2>
              <div className="grid gap-6 sm:grid-cols-3">
                {similar.map((hit) => (
                  <RecipeCard
                    key={hit.recipe.id}
                    recipe={hit.recipe}
                    recommendationReason={`${Math.round(hit.similarity_score * 100)}% flavor match`}
                    scanId={scanId}
                  />
                ))}
              </div>
            </section>
          )}
        </>
      )}
    </AppLayout>
  )
}
