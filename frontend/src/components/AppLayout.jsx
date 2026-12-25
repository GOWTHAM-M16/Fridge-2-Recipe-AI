import { useState } from 'react'
import {
  Camera,
  ChefHat,
  History,
  LayoutDashboard,
  LogOut,
  Menu,
  Star,
  User,
  UtensilsCrossed,
  X,
} from 'lucide-react'
import { Link, NavLink, useNavigate } from 'react-router-dom'
import { useAuth } from '../hooks/useAuth'

const NAV_ITEMS = [
  { to: '/dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { to: '/scanner', label: 'Scanner', icon: Camera },
  { to: '/recipes', label: 'Recipes', icon: UtensilsCrossed },
  { to: '/ratings', label: 'Ratings', icon: Star },
  { to: '/history', label: 'History', icon: History },
  { to: '/profile', label: 'Profile', icon: User },
]

export default function AppLayout({ title, subtitle, actions, children }) {
  const { user, logout } = useAuth()
  const navigate = useNavigate()
  const [mobileOpen, setMobileOpen] = useState(false)

  async function handleLogout() {
    await logout()
    navigate('/login')
  }

  return (
    <div className="min-h-screen bg-luxury-stage text-white">
      <header className="sticky top-0 z-30 border-b border-white/[0.08] bg-[#171717]/95 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setMobileOpen((prev) => !prev)}
              className="rounded-lg border border-white/10 p-1.5 text-[#B0B0B0] transition hover:border-[#A31C1B] hover:text-white lg:hidden"
              aria-label="Toggle navigation"
            >
              {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
            </button>
            <Link to="/dashboard" className="group flex items-center gap-3">
              <span className="flex h-9 w-9 items-center justify-center rounded-lg border border-[#A31C1B]/60 bg-[#A31C1B] text-white shadow-crimson transition group-hover:bg-[#BE2322]">
                <ChefHat className="h-5 w-5" />
              </span>
              <div className="flex flex-col">
                <span className="text-sm font-bold uppercase tracking-[0.22em] text-white">
                  Fridge2Recipe<span className="text-[#A31C1B]">-AI</span>
                </span>
                <span className="hidden text-[9px] uppercase tracking-[0.25em] text-[#B0B0B0] sm:block">
                  Precision Culinary Intelligence
                </span>
              </div>
            </Link>
          </div>

          <nav className="hidden items-center gap-1 lg:flex">
            {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
              <NavLink
                key={to}
                to={to}
                className={({ isActive }) =>
                  `relative inline-flex items-center gap-2 rounded-lg px-3.5 py-2 text-[11px] font-semibold uppercase tracking-[0.16em] transition ${
                    isActive
                      ? 'bg-[#06110C] text-white after:absolute after:inset-x-3 after:bottom-0 after:h-[2px] after:bg-[#A31C1B]'
                      : 'text-[#B0B0B0] hover:bg-white/[0.04] hover:text-white'
                  }`
                }
              >
                <Icon className="h-3.5 w-3.5 text-[#A31C1B]" />
                {label}
              </NavLink>
            ))}
          </nav>

          <div className="flex items-center gap-3">
            <span className="hidden text-xs font-medium tracking-wide text-[#B0B0B0] sm:inline">
              {user?.full_name || user?.username}
            </span>
            <button
              type="button"
              onClick={handleLogout}
              className="inline-flex items-center gap-1.5 rounded-full border border-white/15 bg-[#06110C] px-3.5 py-1.5 text-[11px] font-semibold uppercase tracking-[0.14em] text-[#B0B0B0] transition hover:border-[#A31C1B] hover:text-white"
            >
              <LogOut className="h-3.5 w-3.5 text-[#A31C1B]" />
              Logout
            </button>
          </div>
        </div>

        {mobileOpen && (
          <nav className="border-t border-white/10 bg-[#171717] px-4 py-3 lg:hidden">
            <div className="grid grid-cols-2 gap-2">
              {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
                <NavLink
                  key={to}
                  to={to}
                  onClick={() => setMobileOpen(false)}
                  className={({ isActive }) =>
                    `inline-flex items-center gap-2 rounded-xl px-3 py-2.5 text-xs font-semibold uppercase tracking-[0.14em] ${
                      isActive
                        ? 'border border-[#A31C1B]/60 bg-[#06110C] text-white'
                        : 'text-[#B0B0B0] hover:bg-white/5 hover:text-white'
                    }`
                  }
                >
                  <Icon className="h-4 w-4 text-[#A31C1B]" />
                  {label}
                </NavLink>
              ))}
            </div>
          </nav>
        )}
      </header>

      <main className="mx-auto max-w-7xl px-4 py-8 sm:px-6 sm:py-10 animate-fade-up">
        {(title || actions) && (
          <div className="mb-8 flex flex-col justify-between gap-4 border-b border-white/[0.08] pb-6 sm:flex-row sm:items-end">
            <div>
              {title && (
                <h1 className="font-display text-3xl font-bold tracking-tight text-white sm:text-4xl">
                  {title}
                </h1>
              )}
              {subtitle && (
                <p className="mt-1.5 max-w-2xl text-sm text-[#B0B0B0]">{subtitle}</p>
              )}
            </div>
            {actions && <div className="flex flex-wrap items-center gap-3">{actions}</div>}
          </div>
        )}
        {children}
      </main>
    </div>
  )
}
