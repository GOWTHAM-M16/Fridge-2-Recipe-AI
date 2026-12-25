import { ArrowRight } from 'lucide-react'
import { Link } from 'react-router-dom'

export default function EmptyState({
  icon: Icon,
  title,
  description,
  actionLabel,
  actionTo,
  onAction,
}) {
  return (
    <div className="flex flex-col items-center justify-center rounded-2xl border border-dashed border-white/15 bg-[#171717]/90 px-6 py-14 text-center shadow-luxury">
      {Icon && (
        <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-full border border-[#A31C1B]/40 bg-[#06110C] text-[#A31C1B]">
          <Icon className="h-6 w-6" />
        </div>
      )}
      <h3 className="font-display text-2xl font-semibold tracking-wide text-white">
        {title}
      </h3>
      <p className="mt-2 max-w-md text-sm leading-relaxed text-[#B0B0B0]">
        {description}
      </p>
      {actionLabel && actionTo && (
        <Link
          to={actionTo}
          className="mt-6 inline-flex items-center gap-2 rounded-full bg-[#A31C1B] px-6 py-2.5 text-xs font-semibold uppercase tracking-[0.16em] text-white shadow-crimson transition hover:bg-[#BE2322]"
        >
          {actionLabel}
          <ArrowRight className="h-3.5 w-3.5" />
        </Link>
      )}
      {actionLabel && onAction && !actionTo && (
        <button
          type="button"
          onClick={onAction}
          className="mt-6 inline-flex items-center gap-2 rounded-full bg-[#A31C1B] px-6 py-2.5 text-xs font-semibold uppercase tracking-[0.16em] text-white shadow-crimson transition hover:bg-[#BE2322]"
        >
          {actionLabel}
          <ArrowRight className="h-3.5 w-3.5" />
        </button>
      )}
    </div>
  )
}
