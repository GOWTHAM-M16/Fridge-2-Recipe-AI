import { Loader2 } from 'lucide-react'

export default function LoadingSpinner({ label = 'Loading...' }) {
  return (
    <div className="flex flex-col items-center justify-center gap-3 py-14 text-[#B0B0B0]">
      <div className="relative flex h-12 w-12 items-center justify-center rounded-full border border-white/10 bg-[#171717]">
        <Loader2 className="h-6 w-6 animate-spin text-[#A31C1B]" />
      </div>
      <p className="text-xs font-semibold uppercase tracking-[0.18em] text-[#B0B0B0]">
        {label}
      </p>
    </div>
  )
}
