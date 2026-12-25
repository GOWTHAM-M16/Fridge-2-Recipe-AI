import { useEffect, useState } from 'react'
import { Heart, Star, ThumbsDown } from 'lucide-react'
import { Link } from 'react-router-dom'
import { extractApiError } from '../api/client'
import { fetchDetailedRatings } from '../api/recipeApi'
import AppLayout from '../components/AppLayout'
import EmptyState from '../components/EmptyState'
import ErrorBanner from '../components/ErrorBanner'
import LoadingSpinner from '../components/LoadingSpinner'

export default function RatingsPage() {
  const [ratings, setRatings] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    let active = true
    fetchDetailedRatings()
      .then((res) => {
        if (active) setRatings(res || [])
      })
      .catch((err) => {
        if (active) setError(extractApiError(err, 'Failed to load ratings.'))
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [])

  return (
    <AppLayout
      title="Ratings & Reviews"
      subtitle="Your 1–5 star ratings, favorites, and feedback powering personalized rankings."
    >
      {error && (
        <div className="mb-4">
          <ErrorBanner message={error} />
        </div>
      )}

      {loading ? (
        <LoadingSpinner label="Loading your recipe ratings..." />
      ) : ratings.length === 0 ? (
        <EmptyState
          icon={Star}
          title="No ratings submitted yet"
          description="Rate recipes from 1 to 5 stars after exploring or cooking to teach the recommendation engine your tastes."
          actionLabel="Explore Recipes"
          actionTo="/recipes"
        />
      ) : (
        <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
          {ratings.map((item) => (
            <div
              key={item.id}
              className="rounded-2xl border border-white/10 bg-[#171717] p-6 shadow-luxury transition hover:border-[#A31C1B]/50"
            >
              <div className="flex items-start justify-between gap-2">
                <div>
                  <p className="eyebrow-label text-[#B0B0B0]">
                    {item.recipe_cuisine} · {item.recipe_category}
                  </p>
                  <Link
                    to={`/recipes/${item.recipe_id}`}
                    className="mt-1 block font-display text-xl font-semibold text-white transition hover:text-[#F28B8A]"
                  >
                    {item.recipe_name}
                  </Link>
                </div>
                <div className="flex items-center gap-2">
                  {item.is_favorite && (
                    <Heart className="h-4 w-4 fill-[#A31C1B] text-[#A31C1B]" />
                  )}
                  {item.is_disliked && <ThumbsDown className="h-4 w-4 text-[#B0B0B0]" />}
                </div>
              </div>
              {item.rating != null && (
                <div className="mt-4 flex items-center gap-1.5">
                  {Array.from({ length: 5 }).map((_, idx) => (
                    <Star
                      key={idx}
                      className={`h-4 w-4 ${
                        idx < item.rating
                          ? 'fill-[#A31C1B] text-[#A31C1B]'
                          : 'text-white/15'
                      }`}
                    />
                  ))}
                  <span className="ml-2 font-mono text-xs text-[#B0B0B0]">
                    {item.rating}/5
                  </span>
                </div>
              )}
              {item.review_text && (
                <p className="mt-3 text-sm leading-relaxed text-[#B0B0B0]">
                  {item.review_text}
                </p>
              )}
            </div>
          ))}
        </div>
      )}
    </AppLayout>
  )
}
