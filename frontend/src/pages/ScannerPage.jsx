import { useEffect, useRef, useState } from 'react'
import { Camera, ImageUp, Loader2, RefreshCw, ScanSearch, Upload } from 'lucide-react'
import { useNavigate } from 'react-router-dom'
import { extractApiError } from '../api/client'
import { uploadFridgeScan } from '../api/scanApi'
import AppLayout from '../components/AppLayout'
import ErrorBanner from '../components/ErrorBanner'

const ACCEPTED_MIME_TYPES = ['image/jpeg', 'image/png', 'image/webp']
const MAX_UPLOAD_BYTES = 10 * 1024 * 1024

export default function ScannerPage() {
  const navigate = useNavigate()
  const fileInputRef = useRef(null)
  const videoRef = useRef(null)
  const streamRef = useRef(null)

  const [mode, setMode] = useState('upload')
  const [selectedFile, setSelectedFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState('')
  const [cameraActive, setCameraActive] = useState(false)
  const [error, setError] = useState('')
  const [scanning, setScanning] = useState(false)

  useEffect(() => {
    return () => {
      stopCameraStream()
      if (previewUrl) URL.revokeObjectURL(previewUrl)
    }
  }, [previewUrl])

  function stopCameraStream() {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop())
      streamRef.current = null
    }
    setCameraActive(false)
  }

  function handleSelectFile(file) {
    setError('')
    if (!file) return
    if (!ACCEPTED_MIME_TYPES.includes(file.type)) {
      setError('Unsupported file type. Please upload a JPEG, PNG, or WebP image.')
      return
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      setError('File is too large. Maximum allowed upload size is 10 MB.')
      return
    }
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    setSelectedFile(file)
    setPreviewUrl(URL.createObjectURL(file))
  }

  async function startCamera() {
    setError('')
    if (!navigator.mediaDevices?.getUserMedia) {
      setError('Camera access is not supported in this browser.')
      return
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 } },
        audio: false,
      })
      streamRef.current = stream
      if (videoRef.current) {
        videoRef.current.srcObject = stream
      }
      setCameraActive(true)
    } catch (err) {
      setError(
        err?.message || 'Unable to access camera. Check browser permissions or upload an image.'
      )
    }
  }

  function captureSnapshot() {
    const video = videoRef.current
    if (!video || !video.videoWidth || !video.videoHeight) {
      setError('Camera stream is not ready yet.')
      return
    }
    const canvas = document.createElement('canvas')
    canvas.width = video.videoWidth
    canvas.height = video.videoHeight
    const ctx = canvas.getContext('2d')
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height)

    canvas.toBlob(
      (blob) => {
        if (!blob) {
          setError('Failed to capture snapshot.')
          return
        }
        const captured = new File([blob], 'camera_fridge_capture.jpg', {
          type: 'image/jpeg',
        })
        stopCameraStream()
        handleSelectFile(captured)
        setMode('upload')
      },
      'image/jpeg',
      0.92
    )
  }

  async function handleRunScan() {
    if (!selectedFile) {
      setError('Please select or capture a refrigerator image first.')
      return
    }
    setError('')
    setScanning(true)
    try {
      const result = await uploadFridgeScan(selectedFile, selectedFile.name)
      navigate(`/scans/${result.id}`, { state: { initialScan: result } })
    } catch (err) {
      setError(extractApiError(err, 'Failed to analyze refrigerator image.'))
    } finally {
      setScanning(false)
    }
  }

  return (
    <AppLayout
      title="Refrigerator Vision Scanner"
      subtitle="Upload a photo or capture live from your camera to detect fresh ingredients."
    >
      <div className="mb-6 flex flex-wrap gap-3">
        <button
          type="button"
          onClick={() => {
            stopCameraStream()
            setMode('upload')
          }}
          className={`inline-flex items-center gap-2 rounded-full px-5 py-2.5 text-xs font-semibold uppercase tracking-[0.16em] transition ${
            mode === 'upload'
              ? 'bg-[#A31C1B] text-white shadow-crimson'
              : 'border border-white/15 bg-[#171717] text-[#B0B0B0] hover:border-[#A31C1B] hover:text-white'
          }`}
        >
          <Upload className="h-4 w-4" />
          Option A · Upload Image
        </button>

        <button
          type="button"
          onClick={() => {
            setMode('camera')
            startCamera()
          }}
          className={`inline-flex items-center gap-2 rounded-full px-5 py-2.5 text-xs font-semibold uppercase tracking-[0.16em] transition ${
            mode === 'camera'
              ? 'bg-[#A31C1B] text-white shadow-crimson'
              : 'border border-white/15 bg-[#171717] text-[#B0B0B0] hover:border-[#A31C1B] hover:text-white'
          }`}
        >
          <Camera className="h-4 w-4" />
          Option B · Device Camera
        </button>
      </div>

      {error && (
        <div className="mb-6">
          <ErrorBanner message={error} onDismiss={() => setError('')} />
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-12">
        <div className="rounded-2xl border border-white/[0.08] bg-[#171717] p-6 shadow-luxury lg:col-span-8">
          {mode === 'camera' ? (
            <div className="space-y-4">
              <div className="relative aspect-video overflow-hidden rounded-xl border border-white/10 bg-[#06110C]">
                <video
                  ref={videoRef}
                  autoPlay
                  playsInline
                  muted
                  className="h-full w-full object-contain"
                />
                {/* Cinematic viewfinder corner reticles */}
                <span className="pointer-events-none absolute left-4 top-4 h-6 w-6 border-l-2 border-t-2 border-[#A31C1B]" />
                <span className="pointer-events-none absolute right-4 top-4 h-6 w-6 border-r-2 border-t-2 border-[#A31C1B]" />
                <span className="pointer-events-none absolute bottom-4 left-4 h-6 w-6 border-b-2 border-l-2 border-[#1E8E5A]" />
                <span className="pointer-events-none absolute bottom-4 right-4 h-6 w-6 border-b-2 border-r-2 border-[#1E8E5A]" />

                {!cameraActive && (
                  <div className="absolute inset-0 flex items-center justify-center font-mono text-xs uppercase tracking-widest text-[#B0B0B0]">
                    Awaiting camera stream...
                  </div>
                )}
              </div>
              <div className="flex flex-wrap gap-3">
                <button
                  type="button"
                  onClick={captureSnapshot}
                  disabled={!cameraActive}
                  className="inline-flex items-center gap-2 rounded-full bg-[#A31C1B] px-6 py-2.5 text-xs font-semibold uppercase tracking-[0.16em] text-white shadow-crimson transition hover:bg-[#BE2322] disabled:opacity-40"
                >
                  <Camera className="h-4 w-4" />
                  Capture Snapshot
                </button>
                <button
                  type="button"
                  onClick={startCamera}
                  className="inline-flex items-center gap-2 rounded-full border border-white/15 bg-[#06110C] px-5 py-2.5 text-xs font-semibold uppercase tracking-[0.14em] text-[#B0B0B0] hover:border-[#A31C1B] hover:text-white"
                >
                  <RefreshCw className="h-4 w-4" />
                  Restart Camera
                </button>
              </div>
            </div>
          ) : (
            <div>
              <input
                ref={fileInputRef}
                type="file"
                accept="image/jpeg,image/png,image/webp"
                onChange={(e) => handleSelectFile(e.target.files?.[0])}
                className="hidden"
              />

              {!previewUrl ? (
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  onDragOver={(e) => e.preventDefault()}
                  onDrop={(e) => {
                    e.preventDefault()
                    handleSelectFile(e.dataTransfer.files?.[0])
                  }}
                  className="group relative flex w-full flex-col items-center justify-center overflow-hidden rounded-2xl border-2 border-dashed border-white/15 bg-[#06110C] px-6 py-20 text-center transition hover:border-[#A31C1B]"
                >
                  <span className="pointer-events-none absolute left-4 top-4 h-5 w-5 border-l-2 border-t-2 border-[#A31C1B]/60 transition group-hover:border-[#A31C1B]" />
                  <span className="pointer-events-none absolute right-4 top-4 h-5 w-5 border-r-2 border-t-2 border-[#A31C1B]/60 transition group-hover:border-[#A31C1B]" />
                  <span className="pointer-events-none absolute bottom-4 left-4 h-5 w-5 border-b-2 border-l-2 border-[#1E8E5A]/60 transition group-hover:border-[#1E8E5A]" />
                  <span className="pointer-events-none absolute bottom-4 right-4 h-5 w-5 border-b-2 border-r-2 border-[#1E8E5A]/60 transition group-hover:border-[#1E8E5A]" />

                  <div className="mb-4 flex h-16 w-16 items-center justify-center rounded-full border border-[#A31C1B]/50 bg-[#171717] text-[#A31C1B] transition group-hover:bg-[#A31C1B] group-hover:text-white">
                    <ImageUp className="h-7 w-7" />
                  </div>
                  <p className="font-display text-2xl font-bold text-white">
                    Drop Refrigerator Image or Click to Browse
                  </p>
                  <p className="mt-2 font-mono text-xs uppercase tracking-wider text-[#B0B0B0]">
                    JPEG · PNG · WebP · Max 10 MB
                  </p>
                </button>
              ) : (
                <div className="space-y-4">
                  <div className="relative overflow-hidden rounded-xl border border-white/15 bg-[#06110C] p-2">
                    <img
                      src={previewUrl}
                      alt="Selected refrigerator preview"
                      className="mx-auto max-h-[460px] w-auto rounded-lg object-contain"
                    />
                  </div>
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <span className="font-mono text-xs text-[#B0B0B0]">
                      {selectedFile?.name} (
                      {Math.round((selectedFile?.size || 0) / 1024)} KB)
                    </span>
                    <button
                      type="button"
                      onClick={() => fileInputRef.current?.click()}
                      className="rounded-full border border-white/15 bg-[#06110C] px-4 py-1.5 text-xs font-semibold uppercase tracking-wider text-[#B0B0B0] hover:border-[#A31C1B] hover:text-white"
                    >
                      Replace Image
                    </button>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        <aside className="flex flex-col justify-between rounded-2xl border border-white/[0.08] bg-[#171717] p-6 shadow-luxury lg:col-span-4">
          <div>
            <span className="eyebrow-label">How It Works</span>
            <h2 className="mt-1 font-display text-2xl font-bold text-white">
              Quick Scan Guide
            </h2>
            <ul className="mt-5 space-y-4 text-sm text-[#B0B0B0]">
              <li className="flex items-start gap-3">
                <span className="mt-0.5 font-mono text-xs font-semibold text-[#A31C1B]">
                  01
                </span>
                <span>Upload a clear photo or capture your open refrigerator shelves.</span>
              </li>
              <li className="flex items-start gap-3">
                <span className="mt-0.5 font-mono text-xs font-semibold text-[#A31C1B]">
                  02
                </span>
                <span>Review detected boxes or draw custom regions to label missed items.</span>
              </li>
              <li className="flex items-start gap-3">
                <span className="mt-0.5 font-mono text-xs font-semibold text-[#1E8E5A]">
                  03
                </span>
                <span>Confirm detected ingredients to unlock recipes you can cook now.</span>
              </li>
            </ul>
          </div>

          <button
            type="button"
            disabled={!selectedFile || scanning}
            onClick={handleRunScan}
            className="mt-8 inline-flex w-full items-center justify-center gap-2 rounded-full bg-[#A31C1B] px-5 py-3.5 text-xs font-semibold uppercase tracking-[0.18em] text-white shadow-crimson transition hover:bg-[#BE2322] disabled:cursor-not-allowed disabled:opacity-40"
          >
            {scanning ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Detecting Ingredients...
              </>
            ) : (
              <>
                <ScanSearch className="h-4 w-4" />
                Scan Refrigerator Ingredients
              </>
            )}
          </button>
        </aside>
      </div>
    </AppLayout>
  )
}
