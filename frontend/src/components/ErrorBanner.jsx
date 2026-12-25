import { AlertCircle } from 'lucide-react'

export default function ErrorBanner({ message, onDismiss }) {
  if (!message) return null
  return (
    <div
      role="alert"
      className="flex items-start justify-between gap-3 rounded-xl border border-[#A31C1B]/60 bg-[#A31C1B]/15 px-4 py-3 text-sm text-white"
    >
      <div className="flex items-start gap-2.5">
        <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-[#ef6867]" />
        <span>{message}</span>
      </div>
      {onDismiss && (
        <button
          type="button"
          onClick={onDismiss}
          className="text-xs font-semibold uppercase tracking-wider text-[#B0B0B0] transition hover:text-white"
        >
          Dismiss
        </button>
      )}
    </div>
  )
}
