import { useEffect, useState } from 'react'
import {
  Check,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Pause,
  Play,
  RotateCcw,
  Timer,
} from 'lucide-react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import { extractApiError } from '../api/client'
import {
  completeCookAlong,
  startCookAlong,
  updateCookAlongProgress,
} from '../api/cookAlongApi'
import { fetchRecipeDetail } from '../api/recipeApi'
import AppLayout from '../components/AppLayout'
import CookingAssistantPanel from '../components/CookingAssistantPanel'
import ErrorBanner from '../components/ErrorBanner'
import LoadingSpinner from '../components/LoadingSpinner'
import StarRatingPanel from '../components/StarRatingPanel'

function formatDuration(totalSeconds) {
  const mins = Math.floor(totalSeconds / 60)
  const secs = totalSeconds % 60
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`
}

function playTimerChime() {
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext
    if (!AudioCtx) return
    const ctx = new AudioCtx()
    const osc = ctx.createOscillator()
    const gain = ctx.createGain()
    osc.type = 'sine'
    osc.frequency.setValueAtTime(880, ctx.currentTime)
    gain.gain.setValueAtTime(0.15, ctx.currentTime)
    osc.connect(gain)
    gain.connect(ctx.destination)
    osc.start()
    osc.stop(ctx.currentTime + 0.4)
  } catch {
    // Ignore audio restriction if browser blocks sound.
  }
}

export default function CookAlongPage() {
  const { recipeId } = useParams()
  const [searchParams] = useSearchParams()
  const scanIdParam = searchParams.get('scanId')
  const scanId = scanIdParam ? Number(scanIdParam) : null

  const [recipe, setRecipe] = useState(null)
  const [session, setSession] = useState(null)
  const [checkedIngredients, setCheckedIngredients] = useState({})
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [isCompleted, setIsCompleted] = useState(false)

  // Countdown timer state
  const [timerSeconds, setTimerSeconds] = useState(0)
  const [timerRunning, setTimerRunning] = useState(false)
  const [customMinutes, setCustomMinutes] = useState(5)

  useEffect(() => {
    let active = true
    setLoading(true)
    setError('')

    Promise.all([fetchRecipeDetail(recipeId), startCookAlong(recipeId)])
      .then(([rec, sess]) => {
        if (!active) return
        setRecipe(rec)
        setSession(sess)
        setIsCompleted(sess.activity_type === 'cook_along_completed')
      })
      .catch((err) => {
        if (active) setError(extractApiError(err, 'Unable to start Cook-Along session.'))
      })
      .finally(() => {
        if (active) setLoading(false)
      })

    return () => {
      active = false
    }
  }, [recipeId])

  useEffect(() => {
    if (!timerRunning) return
    const interval = window.setInterval(() => {
      setTimerSeconds((prev) => {
        if (prev <= 1) {
          window.clearInterval(interval)
          setTimerRunning(false)
          playTimerChime()
          return 0
        }
        return prev - 1
      })
    }, 1000)
    return () => window.clearInterval(interval)
  }, [timerRunning])

  const steps = recipe?.instructions || []
  const currentStep = session?.current_step || 0
  const completedSteps = session?.completed_steps || []
  const suggestedSeconds = session?.suggested_step_timers_seconds?.[currentStep] ?? null

  async function syncProgress(nextStep, nextCompleted) {
    setSession((prev) =>
      prev ? { ...prev, current_step: nextStep, completed_steps: nextCompleted } : prev
    )
    try {
      const updated = await updateCookAlongProgress(recipeId, {
        current_step: nextStep,
        completed_steps: nextCompleted,
      })
      setSession(updated)
    } catch (err) {
      setError(extractApiError(err, 'Failed to save step progress.'))
    }
  }

  function handlePrevStep() {
    if (currentStep > 0) {
      syncProgress(currentStep - 1, completedSteps)
    }
  }

  function handleNextStep() {
    const nextCompleted = completedSteps.includes(currentStep)
      ? completedSteps
      : [...completedSteps, currentStep]
    if (currentStep + 1 < steps.length) {
      syncProgress(currentStep + 1, nextCompleted)
    }
  }

  function toggleStepDone(idx) {
    const nextCompleted = completedSteps.includes(idx)
      ? completedSteps.filter((i) => i !== idx)
      : [...completedSteps, idx]
    syncProgress(currentStep, nextCompleted)
  }

  async function handleFinishCooking() {
    setError('')
    try {
      const allIndices = steps.map((_, idx) => idx)
      const done = await completeCookAlong(recipeId, {
        completed_steps: allIndices,
      })
      setSession(done)
      setIsCompleted(true)
    } catch (err) {
      setError(extractApiError(err, 'Failed to complete cooking session.'))
    }
  }

  function startCountdown(seconds) {
    setTimerSeconds(seconds)
    setTimerRunning(true)
  }

  return (
    <AppLayout
      title={recipe ? `Cook Along: ${recipe.name}` : 'Cook-Along Assistant'}
      subtitle="Hands-free step navigation, studio chronograph timers, ingredient checklist, and post-cooking rating."
      actions={
        <Link
          to={`/recipes/${recipeId}${scanId ? `?scanId=${scanId}` : ''}`}
          className="rounded-full border border-white/15 bg-[#171717] px-5 py-2.5 text-xs font-semibold uppercase tracking-[0.14em] text-white transition hover:border-white/35"
        >
          Back to Recipe
        </Link>
      }
    >
      {error && (
        <div className="mb-4">
          <ErrorBanner message={error} onDismiss={() => setError('')} />
        </div>
      )}

      {loading || !recipe || !session ? (
        <LoadingSpinner label="Preparing Cook-Along workspace..." />
      ) : (
        <div className="grid gap-8 lg:grid-cols-12">
          <div className="space-y-6 lg:col-span-8">
            <div className="rounded-2xl border border-white/10 bg-[#171717] p-6 shadow-luxury sm:p-8">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <span className="rounded-full border border-[#A31C1B]/50 bg-[#A31C1B]/20 px-4 py-1.5 font-mono text-xs font-bold uppercase tracking-[0.14em] text-white">
                  Step {currentStep + 1} of {steps.length}
                </span>
                <button
                  type="button"
                  onClick={() => toggleStepDone(currentStep)}
                  className={`inline-flex items-center gap-1.5 rounded-full px-4 py-2 text-xs font-semibold uppercase tracking-[0.12em] transition ${
                    completedSteps.includes(currentStep)
                      ? 'bg-[#1E8E5A] text-white'
                      : 'border border-white/15 bg-[#06110C] text-[#B0B0B0] hover:border-white/35 hover:text-white'
                  }`}
                >
                  <Check className="h-3.5 w-3.5" />
                  {completedSteps.includes(currentStep) ? 'Step Completed' : 'Mark Step Done'}
                </button>
              </div>

              <div className="mt-5 h-2 w-full overflow-hidden rounded-full border border-white/10 bg-[#06110C]">
                <div
                  className="h-full bg-[#A31C1B] transition-all duration-300"
                  style={{
                    width: `${steps.length ? ((currentStep + 1) / steps.length) * 100 : 100}%`,
                  }}
                />
              </div>

              <p className="mt-8 font-display text-2xl font-semibold leading-relaxed text-white sm:text-3xl">
                {steps[currentStep]}
              </p>

              {suggestedSeconds && (
                <div className="mt-6">
                  <button
                    type="button"
                    onClick={() => startCountdown(suggestedSeconds)}
                    className="inline-flex items-center gap-2 rounded-full border border-[#A31C1B]/50 bg-[#A31C1B]/15 px-4 py-2 text-xs font-semibold uppercase tracking-[0.12em] text-[#F28B8A] transition hover:bg-[#A31C1B] hover:text-white"
                  >
                    <Timer className="h-4 w-4" />
                    Start Step Timer ({formatDuration(suggestedSeconds)})
                  </button>
                </div>
              )}

              <div className="mt-8 flex flex-wrap items-center justify-between gap-3 border-t border-white/10 pt-6">
                <button
                  type="button"
                  disabled={currentStep === 0}
                  onClick={handlePrevStep}
                  className="inline-flex items-center gap-1.5 rounded-full border border-white/15 bg-[#06110C] px-5 py-3 text-xs font-semibold uppercase tracking-[0.14em] text-[#B0B0B0] transition hover:border-white/35 hover:text-white disabled:cursor-not-allowed disabled:opacity-35"
                >
                  <ChevronLeft className="h-4 w-4" />
                  Previous Step
                </button>

                {currentStep + 1 < steps.length ? (
                  <button
                    type="button"
                    onClick={handleNextStep}
                    className="inline-flex items-center gap-1.5 rounded-full bg-[#A31C1B] px-6 py-3 text-xs font-semibold uppercase tracking-[0.14em] text-white shadow-crimson transition hover:bg-[#BE2322]"
                  >
                    Next Step
                    <ChevronRight className="h-4 w-4" />
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={handleFinishCooking}
                    className="inline-flex items-center gap-2 rounded-full bg-[#1E8E5A] px-6 py-3 text-xs font-semibold uppercase tracking-[0.14em] text-white transition hover:bg-[#22c55e]"
                  >
                    <CheckCircle2 className="h-4 w-4" />
                    {isCompleted ? 'Cooking Completed' : 'Finish Cooking'}
                  </button>
                )}
              </div>
            </div>

            {isCompleted && (
              <div className="space-y-4">
                <div className="rounded-2xl border border-[#1E8E5A]/45 bg-[#171717] p-5 text-sm text-[#B0B0B0] shadow-luxury">
                  <strong className="text-[#4ADE80]">Nice work!</strong> This recipe has been logged
                  to your cooking history. Rate it below to improve future recommendations.
                </div>
                <StarRatingPanel recipeId={recipe.id} />
              </div>
            )}

            <CookingAssistantPanel recipeId={recipe.id} scanId={scanId} />
          </div>

          <aside className="space-y-6 lg:col-span-4">
            <div className="rounded-2xl border border-white/10 bg-[#171717] p-6 shadow-luxury">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Timer className="h-4 w-4 text-[#A31C1B]" />
                  <h2 className="font-display text-xl font-semibold text-white">
                    Cooking Timer
                  </h2>
                </div>
                {timerRunning && (
                  <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-[0.14em] text-[#F28B8A]">
                    <span className="h-2 w-2 animate-pulse rounded-full bg-[#A31C1B]" />
                    Active
                  </span>
                )}
              </div>

              <div className="mt-4 rounded-2xl border border-white/10 bg-[#06110C] py-6 text-center font-mono text-5xl font-bold tracking-widest text-white">
                {formatDuration(timerSeconds)}
              </div>

              <div className="mt-4 flex gap-2">
                <button
                  type="button"
                  disabled={timerSeconds === 0}
                  onClick={() => setTimerRunning((r) => !r)}
                  className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-full bg-[#A31C1B] py-2.5 text-xs font-semibold uppercase tracking-[0.12em] text-white shadow-crimson transition hover:bg-[#BE2322] disabled:cursor-not-allowed disabled:opacity-35"
                >
                  {timerRunning ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                  {timerRunning ? 'Pause' : 'Resume'}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setTimerRunning(false)
                    setTimerSeconds(0)
                  }}
                  className="inline-flex items-center gap-1.5 rounded-full border border-white/15 bg-[#06110C] px-4 py-2.5 text-xs font-semibold uppercase tracking-[0.12em] text-[#B0B0B0] transition hover:border-white/35 hover:text-white"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  Reset
                </button>
              </div>

              <div className="mt-4 flex gap-2 border-t border-white/10 pt-4">
                <input
                  type="number"
                  min={1}
                  max={180}
                  value={customMinutes}
                  onChange={(e) => setCustomMinutes(Number(e.target.value) || 1)}
                  className="w-20 rounded-xl border border-white/15 bg-[#06110C] px-3 py-2 font-mono text-xs text-white outline-none focus:border-[#A31C1B]"
                />
                <button
                  type="button"
                  onClick={() => startCountdown(Math.max(1, customMinutes) * 60)}
                  className="flex-1 rounded-xl border border-white/15 bg-[#06110C] px-3 py-2 text-xs font-semibold uppercase tracking-[0.12em] text-white transition hover:border-[#A31C1B]"
                >
                  Set {customMinutes} min
                </button>
              </div>
            </div>

            <div className="rounded-2xl border border-white/10 bg-[#171717] p-6 shadow-luxury">
              <p className="eyebrow-label text-[#B0B0B0]">Mise en Place</p>
              <h2 className="mt-1 font-display text-xl font-semibold text-white">
                Ingredients &amp; Quantities
              </h2>
              <ul className="mt-4 space-y-2 text-sm">
                {recipe.ingredients.map((item, idx) => (
                  <li key={`${item.name}-${idx}`}>
                    <label className="flex cursor-pointer items-center justify-between gap-2 rounded-xl px-2.5 py-2 transition hover:bg-[#06110C]">
                      <span className="flex items-center gap-2.5">
                        <input
                          type="checkbox"
                          checked={Boolean(checkedIngredients[idx])}
                          onChange={() =>
                            setCheckedIngredients((prev) => ({
                              ...prev,
                              [idx]: !prev[idx],
                            }))
                          }
                          className="h-4 w-4 accent-[#A31C1B]"
                        />
                        <span
                          className={`capitalize ${
                            checkedIngredients[idx]
                              ? 'text-[#B0B0B0]/45 line-through'
                              : 'text-white'
                          }`}
                        >
                          {item.name}
                        </span>
                      </span>
                      <span className="font-mono text-xs font-medium text-[#B0B0B0]">
                        {item.quantity} {item.unit}
                      </span>
                    </label>
                  </li>
                ))}
              </ul>
            </div>
          </aside>
        </div>
      )}
    </AppLayout>
  )
}
