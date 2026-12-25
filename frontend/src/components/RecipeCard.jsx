import { useEffect, useState } from 'react'
import { Clock, ChefHat, Sparkles, Star } from 'lucide-react'
import { Link } from 'react-router-dom'
import { getRecipeFallbackSvg, getRecipePhotoUrl } from '../utils/recipeImages'

const STATUS_BADGE = {
  CAN_MAKE_NOW: {
    label: 'Can Make Now',
    cls: 'border-[#1E8E5A]/60 bg-[#06110C]/90 text-emerald-300',
  },
  ALMOST_READY: {
    label: 'Almost Ready',
    cls: 'border-[#A31C1B]/70 bg-[#06110C]/90 text-[#ff9b9a]',
  },
  ALTERNATIVE_RECIPE: {
    label: 'Substitution Ready',
    cls: 'border-white/25 bg-[#06110C]/90 text-white',
  },
}

function cleanInsightReason(reason, statusKey) {
  if (!reason) return ''
  if (statusKey === 'CAN_MAKE_NOW') {
    const stripped = reason
      .replace(/^All\s+\d+\s+required ingredients confirmed available\.\s*/i, '')
      .trim()
    return stripped
  }
  return reason
}

export default function RecipeCard({
  recipe,
  matchStatus,
  coveragePercent,
  missingIngredients = [],
  recommendationReason = '',
  scanId = null,
}) {
  const statusKey = matchStatus || recipe.match_status
  const badge = STATUS_BADGE[statusKey] || {
    label: recipe.category || 'Recipe',
    cls: 'border-white/15 bg-[#06110C]/90 text-[#B0B0B0]',
  }
  const totalTime =
    recipe.total_time_minutes ??
    (recipe.prep_time_minutes || 0) + (recipe.cook_time_minutes || 0)
  const missing = missingIngredients.length
    ? missingIngredients
    : recipe.missing_ingredients || []
  const coverage = coveragePercent ?? recipe.coverage_percent
  const rawReason = recommendationReason || recipe.recommendation_reason
  const insight = cleanInsightReason(rawReason, statusKey)
  const query = scanId ? `?scanId=${scanId}` : ''

  const primaryUrl = getRecipePhotoUrl(recipe)
  const fallbackUrl = getRecipeFallbackSvg(recipe)
  const [imgStage, setImgStage] = useState(0) // 0=primary, 1=svg fallback, 2=icon fallback
  useEffect(() => {
    setImgStage(0)
  }, [primaryUrl])
  const activeSrc = imgStage === 0 ? primaryUrl : imgStage === 1 ? fallbackUrl : ''

  return (
    <article className="group flex flex-col overflow-hidden rounded-2xl border border-white/[0.08] bg-[#171717] shadow-luxury transition duration-300 hover:-translate-y-1 hover:border-[#A31C1B]/60">
      <div className="relative h-48 w-full overflow-hidden bg-[#06110C]">
        {activeSrc ? (
          <img
            src={activeSrc}
            alt={recipe.name}
            onError={() => {
              if (imgStage === 0 && fallbackUrl && fallbackUrl !== primaryUrl) {
                setImgStage(1)
              } else {
                setImgStage(2)
              }
            }}
            className="h-full w-full object-cover transition duration-500 group-hover:scale-105"
            loading="lazy"
          />
        ) : (
          <div className="flex h-full w-full flex-col items-center justify-center gap-2 text-[#B0B0B0]/70">
            <ChefHat className="h-10 w-10 text-[#A31C1B]" />
            <span className="text-[11px] uppercase tracking-widest">
              {recipe.category}
            </span>
          </div>
        )}
        <div className="pointer-events-none absolute inset-0 bg-gradient-to-t from-[#171717] via-transparent to-black/40" />

        <span
          className={`absolute left-3 top-3 rounded-full border px-3 py-1 text-[10px] font-semibold uppercase tracking-[0.16em] backdrop-blur-sm ${badge.cls}`}
        >
          {badge.label}
        </span>

        {coverage != null && (
          <span className="absolute right-3 top-3 rounded-full border border-white/15 bg-[#171717]/90 px-2.5 py-1 font-mono text-[11px] font-semibold text-white backdrop-blur-sm">
            {Math.round(coverage)}%
          </span>
        )}
      </div>

      <div className="flex flex-1 flex-col p-5">
        <div className="flex items-start justify-between gap-2">
          <h3 className="line-clamp-2 min-h-[3.2rem] font-display text-xl font-bold leading-snug tracking-tight text-white">
            {recipe.name}
          </h3>
          {recipe.average_rating != null && (
            <span className="inline-flex shrink-0 items-center gap-1 rounded-full border border-[#A31C1B]/40 bg-[#06110C] px-2.5 py-0.5 font-mono text-xs font-semibold text-white">
              <Star className="h-3.5 w-3.5 fill-[#A31C1B] text-[#A31C1B]" />
              {Number(recipe.average_rating).toFixed(1)}
            </span>
          )}
        </div>

        <div className="mt-2 flex flex-wrap items-center gap-2.5 text-[11px] uppercase tracking-[0.14em] text-[#B0B0B0]">
          <span className="inline-flex items-center gap-1.5 text-white">
            <Clock className="h-3.5 w-3.5 text-[#A31C1B]" />
            {totalTime} min
          </span>
          <span>·</span>
          <span>{recipe.difficulty}</span>
          <span>·</span>
          <span>{recipe.cuisine}</span>
        </div>

        {missing.length > 0 ? (
          <p className="mt-3 line-clamp-2 text-xs text-[#ff9b9a]">
            <span className="font-semibold uppercase tracking-wider text-[#A31C1B]">
              Missing:
            </span>{' '}
            {missing.join(', ')}
          </p>
        ) : (
          statusKey === 'CAN_MAKE_NOW' && (
            <p className="mt-3 text-xs font-medium text-emerald-400">
              All required ingredients confirmed.
            </p>
          )
        )}

        {insight && (
          <p className="mt-2 line-clamp-2 flex items-start gap-1.5 text-xs leading-relaxed text-[#B0B0B0]">
            <Sparkles className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#A31C1B]" />
            <span>{insight}</span>
          </p>
        )}

        <div className="mt-auto flex items-center gap-2.5 pt-5">
          <Link
            to={`/recipes/${recipe.id}${query}`}
            className="flex-1 rounded-xl bg-[#A31C1B] px-3 py-2.5 text-center text-[11px] font-semibold uppercase tracking-[0.16em] text-white shadow-crimson transition hover:bg-[#BE2322]"
          >
            View Recipe
          </Link>
          <Link
            to={`/cook-along/${recipe.id}${query}`}
            className="rounded-xl border border-white/15 bg-[#06110C] px-3.5 py-2.5 text-[11px] font-semibold uppercase tracking-[0.14em] text-[#B0B0B0] transition hover:border-[#A31C1B] hover:text-white"
          >
            Cook
          </Link>
        </div>
      </div>
    </article>
  )
}
