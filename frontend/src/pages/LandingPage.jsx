import { useEffect, useState } from 'react'
import {
  ArrowRight,
  Camera,
  CheckCircle2,
  ChefHat,
  ScanSearch,
  Timer,
  UtensilsCrossed,
} from 'lucide-react'
import { Link } from 'react-router-dom'
import { fetchModelReadiness } from '../api/client'
import { useAuth } from '../hooks/useAuth'

const WORKFLOW_STEPS = [
  {
    step: '01',
    icon: Camera,
    title: 'Take a photo',
    desc: 'Use your camera or upload a fridge photo.',
  },
  {
    step: '02',
    icon: ScanSearch,
    title: 'Review the scan',
    desc: 'See which foods the scanner found in your photo.',
  },
  {
    step: '03',
    icon: CheckCircle2,
    title: 'Confirm ingredients',
    desc: 'Fix a label, add a missing item or remove a mistake.',
  },
  {
    step: '04',
    icon: UtensilsCrossed,
    title: 'Choose a recipe',
    desc: 'Compare recipes by ingredients you have and what you still need.',
  },
  {
    step: '05',
    icon: Timer,
    title: 'Cook along',
    desc: 'Follow each step and set timers while you cook.',
  },
]

export default function LandingPage() {
  const { isAuthenticated } = useAuth()
  const [recipeCount, setRecipeCount] = useState(null)

  useEffect(() => {
    let active = true
    fetchModelReadiness()
      .then(({ recipes_seeded }) => {
        if (active) setRecipeCount(recipes_seeded)
      })
      .catch(() => {
        if (active) setRecipeCount(null)
      })
    return () => {
      active = false
    }
  }, [])

  return (
    <div className="min-h-screen bg-[#06110C] text-white">
      <header className="sticky top-0 z-30 border-b border-white/[0.08] bg-[#171717]/95 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl items-center justify-between gap-2 px-4 py-4 sm:px-6">
          <Link to="/" className="flex items-center gap-3">
            <span className="flex h-9 w-9 items-center justify-center rounded-lg bg-[#A31C1B] text-white shadow-crimson">
              <ChefHat className="h-5 w-5" />
            </span>
            <span className="text-[10px] font-bold uppercase tracking-[0.12em] text-white sm:text-sm sm:tracking-[0.26em]">
              Fridge2Recipe<span className="text-[#A31C1B]">-AI</span>
            </span>
          </Link>

          <nav className="hidden items-center gap-8 text-[11px] font-semibold uppercase tracking-[0.2em] text-[#B0B0B0] md:flex">
            <a href="#workflow" className="transition hover:text-white">
              How It Works
            </a>
            <Link to="/recipes" className="transition hover:text-white">
              Recipes
            </Link>
          </nav>

          <div className="flex items-center gap-3">
            {isAuthenticated ? (
              <Link
                to="/dashboard"
                className="inline-flex items-center gap-2 rounded-full bg-[#A31C1B] px-5 py-2 text-[11px] font-semibold uppercase tracking-[0.18em] text-white shadow-crimson transition hover:bg-[#BE2322]"
              >
                Dashboard
                <ArrowRight className="h-3.5 w-3.5" />
              </Link>
            ) : (
              <>
                <Link
                  to="/login"
                  className="whitespace-nowrap rounded-full px-1 py-2 sm:px-4 text-[11px] font-semibold uppercase tracking-[0.18em] text-[#B0B0B0] transition hover:text-white"
                >
                  Sign In
                </Link>
                <Link
                  to="/register"
                  className="hidden rounded-full bg-[#A31C1B] px-5 py-2 sm:block text-[11px] font-semibold uppercase tracking-[0.18em] text-white shadow-crimson transition hover:bg-[#BE2322]"
                >
                  Get Started
                </Link>
              </>
            )}
          </div>
        </div>
      </header>

      <section className="relative overflow-hidden border-b border-white/[0.08] bg-[#06110C]">
        <div
          aria-hidden="true"
          className="pointer-events-none absolute -top-24 left-[36%] h-[140%] w-44 -skew-x-12 bg-gradient-to-b from-[#A31C1B]/55 via-[#A31C1B]/25 to-transparent blur-2xl"
        />
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-x-0 bottom-0 h-44 bg-gradient-to-t from-[#A31C1B]/25 via-[#06110C]/40 to-transparent"
        />

        <div className="relative mx-auto grid max-w-7xl items-center gap-12 px-6 py-14 lg:grid-cols-12 lg:py-20">
          <div className="relative lg:col-span-7">
            <div className="relative overflow-hidden rounded-2xl border border-white/10 bg-[#171717] shadow-luxury">
              <img
                src="/images/recipes/breakfast.jpg"
                alt="Omelette served with roasted tomatoes"
                className="h-[360px] w-full object-cover sm:h-[440px]"
              />
            </div>
          </div>

          <div className="relative flex flex-col justify-center lg:col-span-5">
            <h1 className="font-display text-5xl font-bold leading-[1.02] text-white sm:text-7xl">
              Cook with <span className="block text-[#EF746B]">what you have</span>
            </h1>
            <p className="mt-6 max-w-md text-sm leading-relaxed text-[#B0B0B0] sm:text-base">
              Take a photo of your fridge, check the ingredients and find
              recipes that fit your preferences.
            </p>

            <div className="mt-8 flex flex-wrap items-center gap-4">
              <Link
                to={isAuthenticated ? '/scanner' : '/register'}
                className="inline-flex items-center gap-2.5 rounded-full bg-[#A31C1B] px-7 py-3 text-xs font-semibold uppercase tracking-[0.18em] text-white shadow-crimson transition hover:bg-[#BE2322]"
              >
                {isAuthenticated ? 'Scan Refrigerator' : 'Get Started'}
                <ArrowRight className="h-4 w-4" />
              </Link>

              <Link
                to={isAuthenticated ? '/recipes' : '/login'}
                className="inline-flex items-center gap-3 rounded-full border border-white/25 bg-[#171717]/70 px-6 py-3 text-xs font-semibold uppercase tracking-[0.18em] text-white transition hover:border-[#A31C1B] hover:bg-[#171717]"
              >
                Browse Recipes
                <ArrowRight className="h-3.5 w-3.5 text-[#B0B0B0]" />
              </Link>
            </div>

            <div className="mt-10 flex items-center gap-4 rounded-2xl border border-white/10 bg-[#171717]/90 p-3 backdrop-blur">
              <img
                src="/images/recipes/pasta.jpg"
                alt="Spaghetti with cherry tomatoes"
                className="h-16 w-24 shrink-0 rounded-xl object-cover"
              />
              <div className="min-w-0 flex-1">
                <p className="text-xs font-semibold uppercase tracking-[0.14em] text-[#EF928A]">
                  {recipeCount == null ? 'Recipe collection' : `${recipeCount} recipes`}
                </p>
                <p className="mt-0.5 font-display text-lg font-semibold text-white">
                  Indian and international dishes
                </p>
              </div>
            </div>
          </div>
        </div>
      </section>

      <section id="workflow" className="scroll-mt-20 bg-[#06110C] py-12">
        <div className="mx-auto max-w-7xl px-6">
          <h2 className="mb-8 font-display text-4xl font-bold text-white">How it works</h2>

          <div className="grid gap-4 md:grid-cols-5">
            {WORKFLOW_STEPS.map(({ step, icon: Icon, title, desc }, idx) => (
              <div
                key={step}
                className="relative flex flex-col rounded-2xl border border-white/[0.08] bg-[#171717] p-5 shadow-luxury transition hover:border-[#A31C1B]/60"
              >
                <div className="flex items-center justify-between">
                  <span className="font-mono text-xs font-bold text-[#EF928A]">
                    STEP {step}
                  </span>
                  <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-white/10 bg-[#06110C] text-[#EF928A]">
                    <Icon className="h-4 w-4" />
                  </div>
                </div>
                <h3 className="mt-4 font-display text-xl font-bold text-white">
                  {title}
                </h3>
                <p className="mt-2 text-xs leading-relaxed text-[#B0B0B0]">{desc}</p>
                {idx < WORKFLOW_STEPS.length - 1 && (
                  <ArrowRight
                    aria-hidden="true"
                    className="mt-4 hidden h-4 w-4 self-end text-[#A31C1B]/70 md:block"
                  />
                )}
              </div>
            ))}
          </div>
        </div>
      </section>

      <footer className="border-t border-white/[0.08] bg-[#171717] py-8">
        <div className="mx-auto max-w-7xl px-6 text-xs text-[#B0B0B0]">
          <span className="font-semibold uppercase tracking-[0.2em] text-white">
            Fridge2Recipe<span className="text-[#A31C1B]">-AI</span>
          </span>
        </div>
      </footer>
    </div>
  )
}
