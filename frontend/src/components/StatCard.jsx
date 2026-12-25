export default function StatCard({ label, value, hint, icon: Icon }) {
  return (
    <div className="group relative overflow-hidden rounded-2xl border border-white/[0.08] bg-[#171717] p-5 shadow-luxury transition duration-300 hover:border-[#A31C1B]/50">
      <div className="pointer-events-none absolute inset-x-0 top-0 h-[2px] bg-gradient-to-r from-transparent via-[#A31C1B]/70 to-transparent opacity-0 transition group-hover:opacity-100" />
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-[11px] font-semibold uppercase tracking-[0.18em] text-[#B0B0B0]">
            {label}
          </p>
          <p className="mt-2.5 font-display text-4xl font-bold tracking-tight text-white">
            {value}
          </p>
          {hint && <p className="mt-1.5 text-xs text-[#B0B0B0]/80">{hint}</p>}
        </div>
        {Icon && (
          <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-white/10 bg-[#06110C] text-[#A31C1B] transition group-hover:border-[#A31C1B]/50 group-hover:text-white group-hover:bg-[#A31C1B]">
            <Icon className="h-5 w-5" />
          </div>
        )}
      </div>
    </div>
  )
}
