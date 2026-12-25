import { useState } from 'react'
import { Heart, Star, ThumbsDown } from 'lucide-react'
import { extractApiError } from '../api/client'
import { rateRecipe } from '../api/recipeApi'
import ErrorBanner from './ErrorBanner'

export default function StarRatingPanel({
  recipeId,
  initialRating = null,
  initialReview = '',
  initialFavorite = false,
  initialDisliked = false,
  onSaved,
}) {
  const [rating, setRating] = useState(initialRating)
  const [hoverRating, setHoverRating] = useState(0)
  const [reviewText, setReviewText] = useState(initialReview || '')
  const [isFavorite, setIsFavorite] = useState(initialFavorite)
  const [isDisliked, setIsDisliked] = useState(initialDisliked)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const [savedNotice, setSavedNotice] = useState('')

  async function submitFeedback(override = {}) {
    setError('')
    setSavedNotice('')
    setSaving(true)
    try {
      const payload = {
        rating: override.rating !== undefined ? override.rating : rating,
        review_text: reviewText.trim() || null,
        is_favorite:
          override.is_favorite !== undefined ? override.is_favorite : isFavorite,
        is_disliked:
          override.is_disliked !== undefined ? override.is_disliked : isDisliked,
      }
      const res = await rateRecipe(recipeId, payload)
      setRating(res.rating)
      setIsFavorite(res.is_favorite)
      setIsDisliked(res.is_disliked)
      setSavedNotice('Feedback recorded — recommendation engine updated.')
      onSaved?.(res)
    } catch (err) {
      setError(extractApiError(err, 'Failed to save rating.'))
    } finally {
      setSaving(false)
    }
  }

  return (
    <section className="rounded-2xl border border-white/[0.08] bg-[#171717] p-6 shadow-luxury">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <span className="eyebrow-label">Taste Calibration</span>
          <h2 className="mt-0.5 font-display text-2xl font-bold text-white">
            Rate &amp; Personalize
          </h2>
        </div>
        <div className="flex gap-2">
          <button
            type="button"
            disabled={saving}
            onClick={() => {
              const nextFav = !isFavorite
              setIsFavorite(nextFav)
              if (nextFav) setIsDisliked(false)
              submitFeedback({
                is_favorite: nextFav,
                is_disliked: nextFav ? false : isDisliked,
              })
            }}
            className={`inline-flex items-center gap-1.5 rounded-full border px-3.5 py-1.5 text-xs font-semibold uppercase tracking-wider transition ${
              isFavorite
                ? 'border-[#A31C1B] bg-[#A31C1B] text-white shadow-crimson'
                : 'border-white/15 bg-[#06110C] text-[#B0B0B0] hover:border-[#A31C1B] hover:text-white'
            }`}
          >
            <Heart className={`h-3.5 w-3.5 ${isFavorite ? 'fill-white' : ''}`} />
            {isFavorite ? 'Favorited' : 'Favorite'}
          </button>

          <button
            type="button"
            disabled={saving}
            onClick={() => {
              const nextDis = !isDisliked
              setIsDisliked(nextDis)
              if (nextDis) setIsFavorite(false)
              submitFeedback({
                is_disliked: nextDis,
                is_favorite: nextDis ? false : isFavorite,
              })
            }}
            className={`inline-flex items-center gap-1.5 rounded-full border px-3.5 py-1.5 text-xs font-semibold uppercase tracking-wider transition ${
              isDisliked
                ? 'border-white/40 bg-white/15 text-white'
                : 'border-white/15 bg-[#06110C] text-[#B0B0B0] hover:border-white/40 hover:text-white'
            }`}
          >
            <ThumbsDown className="h-3.5 w-3.5" />
            {isDisliked ? 'Disliked' : 'Not for me'}
          </button>
        </div>
      </div>

      <div className="mt-5 flex items-center gap-1.5 rounded-xl border border-white/[0.08] bg-[#06110C] px-4 py-3">
        {[1, 2, 3, 4, 5].map((star) => {
          const active = star <= (hoverRating || rating || 0)
          return (
            <button
              key={star}
              type="button"
              disabled={saving}
              onMouseEnter={() => setHoverRating(star)}
              onMouseLeave={() => setHoverRating(0)}
              onClick={() => {
                setRating(star)
                submitFeedback({ rating: star })
              }}
              aria-label={`Rate ${star} stars`}
              className="rounded-lg p-1 transition duration-150 hover:scale-125"
            >
              <Star
                className={`h-6 w-6 transition-colors ${
                  active
                    ? 'fill-[#A31C1B] text-[#A31C1B] drop-shadow-[0_0_8px_rgba(163,28,27,0.65)]'
                    : 'text-white/25'
                }`}
              />
            </button>
          )
        })}
        <span className="ml-3 font-mono text-xs text-[#B0B0B0]">
          {rating ? `${rating}.0 / 5.0` : 'Select 1–5 stars'}
        </span>
      </div>

      <div className="mt-4 space-y-3">
        <textarea
          rows={2}
          value={reviewText}
          onChange={(e) => setReviewText(e.target.value)}
          placeholder="Optional chef notes or review..."
          className="w-full rounded-xl border border-white/15 bg-[#06110C] px-3.5 py-2.5 text-sm text-white placeholder-[#B0B0B0]/60 outline-none focus:border-[#A31C1B]"
        />
        <button
          type="button"
          disabled={saving}
          onClick={() => submitFeedback()}
          className="rounded-full bg-[#A31C1B] px-5 py-2 text-xs font-semibold uppercase tracking-[0.16em] text-white shadow-crimson transition hover:bg-[#BE2322] disabled:opacity-50"
        >
          {saving ? 'Saving...' : 'Save Review'}
        </button>
      </div>

      {error && (
        <div className="mt-3">
          <ErrorBanner message={error} />
        </div>
      )}
      {savedNotice && (
        <p className="mt-2.5 text-xs font-medium text-emerald-400">{savedNotice}</p>
      )}
    </section>
  )
}
