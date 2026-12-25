import { Component } from 'react'
import { AlertTriangle, RotateCcw } from 'lucide-react'

export default class ErrorBoundary extends Component {
  constructor(props) {
    super(props)
    this.state = { hasError: false, message: '' }
  }

  static getDerivedStateFromError(error) {
    return {
      hasError: true,
      message: error?.message || 'An unexpected rendering error occurred.',
    }
  }

  render() {
    if (!this.state.hasError) {
      return this.props.children
    }

    return (
      <div className="flex min-h-screen items-center justify-center bg-[#06110C] px-4 text-white">
        <div className="w-full max-w-md rounded-2xl border border-[#A31C1B]/50 bg-[#171717] p-8 text-center shadow-luxury">
          <div className="mx-auto mb-4 flex h-12 w-12 items-center justify-center rounded-xl border border-[#A31C1B]/50 bg-[#06110C] text-[#A31C1B]">
            <AlertTriangle className="h-6 w-6" />
          </div>
          <h1 className="font-display text-2xl font-bold text-white">
            Something went wrong
          </h1>
          <p className="mt-2 text-sm text-[#B0B0B0]">{this.state.message}</p>
          <button
            type="button"
            onClick={() => window.location.assign('/')}
            className="mt-6 inline-flex items-center gap-2 rounded-full bg-[#A31C1B] px-5 py-2.5 text-xs font-semibold uppercase tracking-[0.14em] text-white shadow-crimson transition hover:bg-[#BE2322]"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reload Application
          </button>
        </div>
      </div>
    )
  }
}
