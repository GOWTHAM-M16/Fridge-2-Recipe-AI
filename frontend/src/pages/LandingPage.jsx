import { useEffect, useState } from 'react'
import {
  ArrowRight,
  Camera,
  CheckCircle2,
  ChefHat,
  ScanSearch,
  ShieldCheck,
  Sparkles,
  UtensilsCrossed,
} from 'lucide-react'
import { Link } from 'react-router-dom'
import { fetchHealthStatus, fetchModelReadiness } from '../api/client'
import { useAuth } from '../hooks/useAuth'

const WORKFLOW_STEPS = [
  {
    step: '01',
    icon: Camera,
    title: 'Upload / Scan Fridge',
    desc: 'Upload a photo or capture directly from your device camera.',
  },
  {
    step: '02',
    icon: ScanSearch,
    title: 'Detect Ingredients',
    desc: 'Smart vision automatically locates food items and highlights regions.',
  },
  {
    step: '03',
    icon: CheckCircle2,
    title: 'Confirm Ingredients',
    desc: 'Verify detections, inspect custom areas, and track pantry staples.',
  },
  {
    step: '04',
    icon: UtensilsCrossed,
    title: 'Find Recipes',
    desc: 'Match verified ingredients against dishes ready to cook right now.',
  },
  {
    step: '05',
    icon: Sparkles,
    title: 'Personalized Picks',
    desc: 'Tailored rankings and interactive chef help built around your taste.',
  },
]

export default function LandingPage() {
  const { isAuthenticated } = useAuth()
  const [health, setHealth] = useState(null)
  const [modelsState, setModelsState] = useState(null)
  const [healthError, setHealthError] = useState(null)

  useEffect(() => {
    let active = true
    Promise.all([fetchHealthStatus(), fetchModelReadiness().catch(() => null)])
      .then(([healthData, modelsData]) => {
        if (!active) return
        setHealth(healthData)
        if (modelsData) setModelsState(modelsData)
      })
      .catch((err) => {
        if (active) setHealthError(err?.message || 'Backend offline')
      })
    return () => {
      active = false
    }
  }, [])

  const recipeCount = modelsState?.recipes_seeded || 131

  return (
    <div className="min-h-screen bg-[#06110C] text-white">
      {/* Luxury Charcoal Top Navigation */}
      <header className="sticky top-0 z-30 border-b border-white/[0.08] bg-[#171717]/95 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-6 py-4">
          <Link to="/" className="flex items-center gap-3">
            <span className="flex h-9 w-9 items-center justify-center rounded-lg bg-[#A31C1B] text-white shadow-crimson">
              <ChefHat className="h-5 w-5" />
            </span>
            <span className="text-xs font-bold uppercase tracking-[0.26em] text-white sm:text-sm">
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
                  className="rounded-full px-4 py-2 text-[11px] font-semibold uppercase tracking-[0.18em] text-[#B0B0B0] transition hover:text-white"
                >
                  Sign In
                </Link>
                <Link
                  to="/register"
                  className="rounded-full bg-[#A31C1B] px-5 py-2 text-[11px] font-semibold uppercase tracking-[0.18em] text-white shadow-crimson transition hover:bg-[#BE2322]"
                >
                  Get Started
                </Link>
              </>
            )}
          </div>
        </div>
      </header>

      {/* Cinematic Luxury Automotive-Inspired Hero Stage */}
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
                alt="Studio-lit artisanal dish crafted from confirmed refrigerator ingredients"
                className="h-[360px] w-full object-cover sm:h-[440px]"
              />
              <div className="pointer-events-none absolute inset-0 bg-gradient-to-tr from-[#06110C]/85 via-transparent to-[#A31C1B]/15" />

              <div className="pointer-events-none absolute left-[12%] top-[28%] h-[42%] w-[46%] border-2 border-[#1E8E5A] bg-[#1E8E5A]/10">
                <span className="absolute -top-6 left-0 bg-[#1E8E5A] px-2 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-white">
                  Confirmed · Egg · 98%
                </span>
              </div>
              <div className="pointer-events-none absolute bottom-[16%] right-[8%] h-[34%] w-[28%] border-2 border-[#A31C1B] bg-[#A31C1B]/15">
                <span className="absolute -top-6 left-0 bg-[#A31C1B] px-2 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-white">
                  Crop · Tomato · 94%
                </span>
              </div>

              <div className="absolute bottom-4 left-4 flex items-center gap-2 rounded-full border border-white/15 bg-[#171717]/90 px-3.5 py-1.5 backdrop-blur">
                <span className="h-2 w-2 rounded-full bg-[#A31C1B]" />
                <span className="font-mono text-[10px] uppercase tracking-[0.18em] text-[#B0B0B0]">
                  Private On-Device Intelligence
                </span>
              </div>
            </div>
          </div>

          <div className="relative flex flex-col justify-center lg:col-span-5">
            <p className="eyebrow-label flex items-center gap-2">
              <ShieldCheck className="h-3.5 w-3.5 text-[#A31C1B]" />
              Same Fridge · Smarter Cooking
            </p>

            <h1 className="mt-5 font-display text-6xl font-bold uppercase leading-[0.88] tracking-tight sm:text-7xl">
              <span className="block text-[#A31C1B]">COOK</span>
              <span className="block text-white">DIFFERENTLY</span>
            </h1>

            <p className="mt-6 max-w-md text-sm leading-relaxed text-[#B0B0B0] sm:text-base">
              Scan your refrigerator, confirm detected ingredients in seconds,
              match recipes ready to prepare now, and enjoy guided cooking.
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
                alt="Curated culinary collection preview"
                className="h-16 w-24 shrink-0 rounded-xl object-cover"
              />
              <div className="min-w-0 flex-1">
                <p className="text-[10px] font-semibold uppercase tracking-[0.2em] text-[#A31C1B]">
                  {recipeCount} Curated Recipes
                </p>
                <p className="mt-0.5 truncate font-display text-lg font-semibold text-white">
                  Indian &amp; International Collection
                </p>
                <p className="text-xs text-[#B0B0B0]">
                  {health
                    ? 'Kitchen studio ready to scan'
                    : healthError
                      ? 'Connecting to kitchen assistant...'
                      : 'Preparing kitchen studio...'}
                </p>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Visual 5-Stage Project Workflow */}
      <section id="workflow" className="bg-[#06110C] py-16">
        <div className="mx-auto max-w-7xl px-6">
          <div className="mb-10 flex flex-col justify-between gap-4 border-b border-white/[0.08] pb-6 sm:flex-row sm:items-end">
            <div>
              <span className="eyebrow-label">How It Works</span>
              <h2 className="mt-2 font-display text-4xl font-bold text-white">
                From Fridge Photo to Dinner Plate
              </h2>
            </div>
            <p className="max-w-md text-xs leading-relaxed text-[#B0B0B0]">
              From a single refrigerator image to confirmed ingredients and
              personalized dishes ready to cook.
            </p>
          </div>

          <div className="grid gap-4 md:grid-cols-5">
            {WORKFLOW_STEPS.map(({ step, icon: Icon, title, desc }, idx) => (
              <div
                key={step}
                className="relative flex flex-col rounded-2xl border border-white/[0.08] bg-[#171717] p-5 shadow-luxury transition hover:border-[#A31C1B]/60"
              >
                <div className="flex items-center justify-between">
                  <span className="font-mono text-xs font-bold text-[#A31C1B]">
                    STEP {step}
                  </span>
                  <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-white/10 bg-[#06110C] text-[#A31C1B]">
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

      {/* Clean Consumer Product Footer */}
      <footer className="border-t border-white/[0.08] bg-[#171717] py-8">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-6 text-xs text-[#B0B0B0]">
          <span className="font-semibold uppercase tracking-[0.2em] text-white">
            Fridge2Recipe<span className="text-[#A31C1B]">-AI</span>
          </span>
          <span className="text-xs text-[#B0B0B0]">
            Smart Fridge Scanning · Guided Cook-Along · Personalized Kitchen
          </span>
        </div>
      </footer>
    </div>
  )
}
