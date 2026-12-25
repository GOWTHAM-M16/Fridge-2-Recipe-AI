import { useState } from 'react'
import { Bot, Loader2, Send, Sparkles } from 'lucide-react'
import { extractApiError } from '../api/client'
import { requestRecipeAssist } from '../api/recipeApi'
import ErrorBanner from './ErrorBanner'

export default function CookingAssistantPanel({ recipeId, scanId = null }) {
  const [question, setQuestion] = useState('')
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  async function runAssist(mode, customQuestion = null) {
    setError('')
    setLoading(true)
    try {
      const data = await requestRecipeAssist(recipeId, {
        scan_id: scanId,
        include_pantry: true,
        mode,
        question: customQuestion,
      })
      setResult(data)
    } catch (err) {
      setError(extractApiError(err, 'Unable to reach cooking assistant.'))
    } finally {
      setLoading(false)
    }
  }

  function handleAsk(e) {
    e.preventDefault()
    if (!question.trim()) return
    runAssist('qa', question.trim())
  }

  return (
    <section className="rounded-2xl border border-white/[0.08] bg-[#171717] p-6 shadow-luxury">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-[#A31C1B]/50 bg-[#06110C] text-[#A31C1B]">
            <Bot className="h-5 w-5" />
          </div>
          <div>
            <h2 className="font-display text-2xl font-bold text-white">
              AI Chef Assistant
            </h2>
            <p className="text-xs text-[#B0B0B0]">
              Grounded strictly in your confirmed inventory and this recipe&apos;s data.
            </p>
          </div>
        </div>

        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            disabled={loading}
            onClick={() => runAssist('explain')}
            className="inline-flex items-center gap-1.5 rounded-full bg-[#A31C1B] px-4 py-2 text-xs font-semibold uppercase tracking-[0.14em] text-white shadow-crimson transition hover:bg-[#BE2322] disabled:opacity-50"
          >
            <Sparkles className="h-3.5 w-3.5" />
            Explain Match
          </button>
          <button
            type="button"
            disabled={loading}
            onClick={() => runAssist('substitutions')}
            className="rounded-full border border-white/15 bg-[#06110C] px-4 py-2 text-xs font-semibold uppercase tracking-[0.14em] text-[#B0B0B0] transition hover:border-[#A31C1B] hover:text-white disabled:opacity-50"
          >
            Substitutions
          </button>
        </div>
      </div>

      <form onSubmit={handleAsk} className="mt-4 flex gap-2.5">
        <input
          type="text"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask a cooking question (e.g., how to adjust spice or prep ahead)..."
          className="flex-1 rounded-xl border border-white/15 bg-[#06110C] px-3.5 py-2.5 text-sm text-white placeholder-[#B0B0B0]/60 outline-none focus:border-[#A31C1B]"
        />
        <button
          type="submit"
          disabled={loading || !question.trim()}
          className="inline-flex items-center gap-1.5 rounded-xl bg-[#A31C1B] px-4 py-2.5 text-xs font-semibold uppercase tracking-wider text-white transition hover:bg-[#BE2322] disabled:opacity-40"
        >
          {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
          Ask
        </button>
      </form>

      {error && (
        <div className="mt-4">
          <ErrorBanner message={error} onDismiss={() => setError('')} />
        </div>
      )}

      {loading && (
        <p className="mt-4 font-mono text-xs text-[#B0B0B0]">
          Preparing personalized cooking guidance...
        </p>
      )}

      {result && !loading && (
        <div className="mt-5 space-y-3 rounded-xl border border-white/10 bg-[#06110C] p-4 text-sm">
          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#B0B0B0]">
            <span className="font-semibold uppercase tracking-wider text-emerald-400">
              Verified Against Your Ingredients
            </span>
          </div>

          <p className="leading-relaxed text-white/90">{result.summary}</p>

          {result.answer && (
            <div className="rounded-lg border border-[#A31C1B]/50 bg-[#171717] p-3.5 text-white">
              <p className="text-[10px] font-semibold uppercase tracking-[0.2em] text-[#A31C1B]">
                Direct Answer
              </p>
              <p className="mt-1.5 leading-relaxed text-white/95">{result.answer}</p>
            </div>
          )}

          {result.substitution_advice?.length > 0 && (
            <div>
              <p className="text-xs font-semibold uppercase tracking-wider text-[#B0B0B0]">
                Substitutions
              </p>
              <ul className="mt-1.5 list-disc space-y-1 pl-5 text-xs text-[#B0B0B0]">
                {result.substitution_advice.map((s, idx) => (
                  <li key={idx}>{s}</li>
                ))}
              </ul>
            </div>
          )}

          {result.grounding_warnings?.length > 0 && (
            <p className="text-[11px] text-[#ff9b9a]">
              {result.grounding_warnings.join(' ')}
            </p>
          )}
        </div>
      )}
    </section>
  )
}
