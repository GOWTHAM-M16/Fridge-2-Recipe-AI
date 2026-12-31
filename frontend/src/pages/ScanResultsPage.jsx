import { useCallback, useEffect, useRef, useState } from 'react'
import { Link, useLocation, useNavigate, useParams } from 'react-router-dom'
import {
  ArrowRight,
  Ban,
  Check,
  CheckCheck,
  Loader2,
  MousePointer,
  PlusSquare,
  RefreshCw,
  ScanSearch,
  Sparkles,
  Trash2,
} from 'lucide-react'
import { extractApiError } from '../api/client'
import {
  addPantryItem,
  confirmScanIngredients,
  deletePantryItem,
  fetchPantryItems,
  updatePantryItem,
} from '../api/inventoryApi'
import {
  addScanIngredient,
  cropDetectRegion,
  deleteScanIngredient,
  fetchScanDetail,
  fetchScanImageBlobUrl,
  rescanScanImage,
  updateScanIngredient,
  verifyUncertainScanItems,
} from '../api/scanApi'
import AppLayout from '../components/AppLayout'
import EditableInventoryPanel from '../components/EditableInventoryPanel'
import EmptyState from '../components/EmptyState'
import ErrorBanner from '../components/ErrorBanner'
import InteractiveBBoxCanvas from '../components/InteractiveBBoxCanvas'
import LoadingSpinner from '../components/LoadingSpinner'
import { needsReview } from '../utils/bboxCoords'

export default function ScanResultsPage() {
  const { scanId } = useParams()
  const location = useLocation()
  const navigate = useNavigate()

  const [scan, setScan] = useState(location.state?.initialScan || null)
  const [pantryItems, setPantryItems] = useState([])
  const [imageUrl, setImageUrl] = useState('')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [confirmingAndMatching, setConfirmingAndMatching] = useState(false)
  const [verifyingUncertain, setVerifyingUncertain] = useState(false)
  const [rescanning, setRescanning] = useState(false)

  const photoRef = useRef(null)
  const [showLabels, setShowLabels] = useState(true)
  const [selectedId, setSelectedId] = useState(null)
  const [drawMode, setDrawMode] = useState(false)
  const [draftBox, setDraftBox] = useState(null)
  const [analyzingCrop, setAnalyzingCrop] = useState(false)
  const [cropResult, setCropResult] = useState(null)
  const [draftLabel, setDraftLabel] = useState('')

  useEffect(() => {
    let active = true
    let blobUrlToRevoke = ''

    async function loadScan() {
      setLoading(true)
      setError('')
      try {
        const [detail, blobUrl, pantry] = await Promise.all([
          fetchScanDetail(scanId),
          fetchScanImageBlobUrl(scanId),
          fetchPantryItems(),
        ])
        if (!active) {
          URL.revokeObjectURL(blobUrl)
          return
        }
        blobUrlToRevoke = blobUrl
        setScan(detail)
        setImageUrl(blobUrl)
        setPantryItems(pantry)
        if (detail.ingredients?.length > 0) {
          setSelectedId(detail.ingredients[0].id)
          setDraftLabel(detail.ingredients[0].name)
        }
      } catch (err) {
        if (active) setError(extractApiError(err, 'Failed to load scan details.'))
      } finally {
        if (active) setLoading(false)
      }
    }

    loadScan()
    return () => {
      active = false
      if (blobUrlToRevoke) URL.revokeObjectURL(blobUrlToRevoke)
    }
  }, [scanId])

  const allBoxes = [...(scan?.ingredients || []), ...(draftBox ? [draftBox] : [])]
  const selectedBox = allBoxes.find((item) => item.id === selectedId) || null

  const score = selectedBox?.label_confidence
  const labelEdited = selectedBox && draftLabel.trim().toLowerCase() !== selectedBox.name.toLowerCase()

  function selectRegion(id) {
    const item = allBoxes.find((b) => b.id === id)
    if (!item) return
    setDrawMode(false)
    setSelectedId(id)
    setDraftLabel(id === 'draft' ? '' : item.name)
    setCropResult(null)
  }

  const handleChangeBoxBBox = useCallback((boxId, nextBBox) => {
    if (boxId === 'draft') {
      setDraftBox((prev) => (prev ? { ...prev, bbox: nextBBox } : null))
      return
    }
    setScan((prev) =>
      prev
        ? {
            ...prev,
            ingredients: prev.ingredients.map((item) =>
              item.id === boxId ? { ...item, bbox: nextBBox } : item
            ),
          }
        : prev
    )
  }, [])

  const handleUpdateIngredient = useCallback(
    async (ingredientId, payload) => {
      try {
        const updated = await updateScanIngredient(scanId, ingredientId, payload)
        setScan((prev) =>
          prev
            ? {
                ...prev,
                ingredients: prev.ingredients.map((i) =>
                  i.id === updated.id ? updated : i
                ),
              }
            : prev
        )
      } catch (err) {
        setError(extractApiError(err, 'Failed to update ingredient.'))
      }
    },
    [scanId]
  )

  const handleCommitBoxBBox = useCallback(
    async (boxId, nextBBox) => {
      if (boxId === 'draft') return
      await handleUpdateIngredient(boxId, {
        bbox: {
          x_min: nextBBox[0],
          y_min: nextBBox[1],
          x_max: nextBBox[2],
          y_max: nextBBox[3],
        },
      })
    },
    [handleUpdateIngredient]
  )

  const handleCreateDraftBox = useCallback((origBBox) => {
    const draft = {
      id: 'draft',
      name: 'selected region',
      confidence: 1.0,
      bbox: origBBox,
      source: 'manual',
      is_confirmed: false,
      is_uncertain: true,
    }
    setDraftBox(draft)
    setSelectedId('draft')
    setDraftLabel('')
    setDrawMode(false)
    setCropResult(null)
    setNotice('Region drawn. Click "Analyze Selected Region" or save an ingredient label.')
  }, [])

  async function handleAnalyzeSelectedRegion() {
    if (!selectedBox?.bbox) {
      setError('Select or draw a bounding box on the image first.')
      return
    }
    setError('')
    setNotice('')
    setAnalyzingCrop(true)
    try {
      const [xMin, yMin, xMax, yMax] = selectedBox.bbox
      const res = await cropDetectRegion(scanId, {
        bbox: { x_min: xMin, y_min: yMin, x_max: xMax, y_max: yMax },
        ingredient_id: typeof selectedBox.id === 'number' ? selectedBox.id : null,
      })
      setCropResult(res)

      if (res.updated_ingredient) {
        setScan((prev) => {
          if (!prev) return prev
          const exists = prev.ingredients.some(
            (i) => i.id === res.updated_ingredient.id
          )
          const nextIngredients = exists
            ? prev.ingredients.map((i) =>
                i.id === res.updated_ingredient.id ? res.updated_ingredient : i
              )
            : [...prev.ingredients, res.updated_ingredient]
          return { ...prev, ingredients: nextIngredients }
        })
        if (selectedBox.id === 'draft') setDraftBox(null)
        setSelectedId(res.updated_ingredient.id)
      }

      if (res.detected && res.top_detection) {
        setDraftLabel(res.top_detection.name)
        setNotice(
          `Detected "${res.top_detection.name}" in ${res.total_ms} ms. Confirm or correct below.`
        )
      } else {
        setNotice(
          'No supported food class was recognized in that crop. Enter the ingredient name manually below.'
        )
      }
    } catch (err) {
      setError(extractApiError(err, 'Failed to analyze selected crop region.'))
    } finally {
      setAnalyzingCrop(false)
    }
  }

  async function handleAddManualIngredient(payload) {
    setError('')
    try {
      const created = await addScanIngredient(scanId, payload)
      setScan((prev) =>
        prev ? { ...prev, ingredients: [...prev.ingredients, created] } : prev
      )
      setSelectedId(created.id)
      setDraftLabel(created.name)
      setCropResult(null)
    } catch (err) {
      setError(extractApiError(err, 'Could not add manual ingredient.'))
    }
  }

  async function handleSaveManualOrConfirm() {
    if (!selectedBox) return
    const label = draftLabel.trim()
    if (!label) {
      setError('Enter an ingredient name before saving.')
      return
    }
    setError('')
    if (selectedBox.id === 'draft') {
      const [xMin, yMin, xMax, yMax] = selectedBox.bbox
      await handleAddManualIngredient({
        name: label,
        bbox: { x_min: xMin, y_min: yMin, x_max: xMax, y_max: yMax },
        source: 'manual',
        is_confirmed: true,
      })
      setDraftBox(null)
    } else {
      await handleUpdateIngredient(selectedBox.id, {
        name: label,
        is_confirmed: true,
        is_uncertain: false,
      })
    }
    setNotice(`Confirmed "${label}" in your refrigerator inventory.`)
  }

  async function handleDeleteBox(boxId) {
    setError('')
    if (boxId === 'draft') {
      setDraftBox(null)
      setSelectedId(scan?.ingredients?.[0]?.id ?? null)
      setDraftLabel(scan?.ingredients?.[0]?.name || '')
      setCropResult(null)
      return
    }
    try {
      await deleteScanIngredient(scanId, boxId)
      setScan((prev) => {
        if (!prev) return prev
        const remaining = prev.ingredients.filter((i) => i.id !== boxId)
        if (boxId === selectedId) {
          setSelectedId(remaining[0]?.id ?? null)
          setDraftLabel(remaining[0]?.name || '')
          setCropResult(null)
        }
        return { ...prev, ingredients: remaining }
      })
    } catch (err) {
      setError(extractApiError(err, 'Failed to delete ingredient.'))
    }
  }

  const scanIngredients = scan?.ingredients || []
  const confirmedIngredients = scanIngredients.filter(
    (item) => item.is_confirmed && !item.is_rejected
  )
  const uncertainItems = scanIngredients.filter(
    (item) => needsReview(item) && item.bbox
  )
  const recognizedPendingIds = scanIngredients
    .filter(
      (item) =>
        !item.is_confirmed &&
        !item.is_uncertain &&
        !item.is_rejected &&
        !String(item.name || '').trim().toLowerCase().startsWith('unknown')
    )
    .map((item) => item.id)

  async function handleRescanImage() {
    setRescanning(true)
    setError('')
    setNotice('')
    try {
      const refreshed = await rescanScanImage(scanId)
      setScan(refreshed)
      setSelectedId(refreshed.ingredients?.[0]?.id ?? null)
      setDraftLabel(refreshed.ingredients?.[0]?.name || '')
      setCropResult(null)
      setDraftBox(null)
      setDrawMode(false)
      setNotice(
        `Local AI rescan completed (${refreshed.model_name || 'YOLO'}) in ${refreshed.detection_ms} ms.`
      )
    } catch (err) {
      setError(extractApiError(err, 'Failed to rescan refrigerator image.'))
    } finally {
      setRescanning(false)
    }
  }

  async function handleVerifyUncertainWithAI() {
    setVerifyingUncertain(true)
    setError('')
    setNotice('')
    try {
      const res = await verifyUncertainScanItems(scanId)
      if (!res.vlm_available) {
        setNotice(
          'Smart verification service is unavailable; you can still confirm or edit labels manually below.'
        )
        return
      }
      const nextIngredients = res.ingredients?.length ? res.ingredients : null
      if (nextIngredients) {
        setScan((prev) => (prev ? { ...prev, ingredients: nextIngredients } : prev))
        const stillSelected = nextIngredients.find((item) => item.id === selectedBox?.id)
        if (stillSelected) {
          setDraftLabel(stillSelected.name)
        } else if (nextIngredients.length > 0) {
          setSelectedId(nextIngredients[0].id)
          setDraftLabel(nextIngredients[0].name)
        } else {
          setSelectedId(null)
          setDraftLabel('')
        }
      } else if (res.updated_ingredients?.length > 0) {
        const updatedById = new Map(res.updated_ingredients.map((item) => [item.id, item]))
        setScan((prev) =>
          prev
            ? {
                ...prev,
                ingredients: prev.ingredients.map((item) => updatedById.get(item.id) || item),
              }
            : prev
        )
      }
      const parts = []
      if (res.checked_count > 0) parts.push(`checked ${res.checked_count} uncertain item(s)`)
      if (res.missed_added_count > 0)
        parts.push(`found ${res.missed_added_count} missed ingredient(s)`)
      if (res.removed_count > 0) parts.push(`removed ${res.removed_count} non-food box(es)`)
      setNotice(
        parts.length > 0
          ? `Smart scan ${parts.join(', ')}. Review and confirm ingredients below.`
          : 'Smart verification completed with no additional changes needed. Confirm items below.'
      )
    } catch (err) {
      setError(extractApiError(err, 'Failed to verify uncertain detections.'))
    } finally {
      setVerifyingUncertain(false)
    }
  }

  async function handleConfirmAll(ingredientIds = null) {
    setError('')
    const targetIds = Array.isArray(ingredientIds) ? ingredientIds : null
    try {
      await confirmScanIngredients(scanId, targetIds)
      const idSet = targetIds ? new Set(targetIds) : null
      setScan((prev) =>
        prev
          ? {
              ...prev,
              ingredients: prev.ingredients.map((i) =>
                (idSet === null && !i.is_rejected) || (idSet !== null && idSet.has(i.id) && !i.is_rejected)
                  ? { ...i, is_confirmed: true, is_uncertain: false, verification_status: 'User Confirmed' }
                  : i
              ),
            }
          : prev
      )
      setNotice(
        idSet
          ? `Confirmed ${targetIds.length} detected food ingredient(s) for recipe matching.`
          : 'All refrigerator ingredients confirmed for recipe matching.'
      )
    } catch (err) {
      setError(extractApiError(err, 'Failed to confirm ingredients.'))
    }
  }

  async function handleMatchRecipesAction() {
    if (confirmedIngredients.length > 0) {
      navigate(`/recipes?scanId=${scanId}`)
      return
    }
    if (recognizedPendingIds.length > 0) {
      setConfirmingAndMatching(true)
      setError('')
      try {
        await confirmScanIngredients(scanId, recognizedPendingIds)
        navigate(`/recipes?scanId=${scanId}`)
      } catch (err) {
        setError(extractApiError(err, 'Failed to confirm detected ingredients.'))
      } finally {
        setConfirmingAndMatching(false)
      }
      return
    }
    navigate(`/recipes?scanId=${scanId}`)
  }

  async function handleAddPantry(payload) {
    setError('')
    try {
      const created = await addPantryItem(payload)
      setPantryItems((prev) => [...prev, created])
    } catch (err) {
      setError(extractApiError(err, 'Failed to add pantry staple.'))
    }
  }

  async function handleTogglePantry(item) {
    setError('')
    try {
      const updated = await updatePantryItem(item.id, {
        is_available: !item.is_available,
      })
      setPantryItems((prev) => prev.map((p) => (p.id === updated.id ? updated : p)))
    } catch (err) {
      setError(extractApiError(err, 'Failed to update pantry staple.'))
    }
  }

  async function handleDeletePantry(itemId) {
    setError('')
    try {
      await deletePantryItem(itemId)
      setPantryItems((prev) => prev.filter((p) => p.id !== itemId))
    } catch (err) {
      setError(extractApiError(err, 'Failed to remove pantry staple.'))
    }
  }

  return (
    <AppLayout
      title={`Scan #${scanId} — Vision & Bounding Boxes`}
      subtitle="Verify detected ingredients, inspect custom regions on the photo, and confirm your kitchen inventory."
      actions={
        <button
          type="button"
          disabled={confirmingAndMatching}
          onClick={handleMatchRecipesAction}
          className="inline-flex items-center gap-2 rounded-full bg-[#A31C1B] px-5 py-2.5 text-xs font-semibold uppercase tracking-[0.14em] text-white shadow-crimson transition hover:bg-[#BE2322] disabled:opacity-50"
        >
          {confirmingAndMatching ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
          ) : confirmedIngredients.length > 0 ? (
            <>
              Match Recipes ({confirmedIngredients.length} Confirmed)
              <ArrowRight className="h-3.5 w-3.5" />
            </>
          ) : recognizedPendingIds.length > 0 ? (
            <>
              <CheckCheck className="h-3.5 w-3.5" />
              Confirm Food ({recognizedPendingIds.length}) &amp; Find Recipes
            </>
          ) : (
            <>
              Match Recipes
              <ArrowRight className="h-3.5 w-3.5" />
            </>
          )}
        </button>
      }
    >
      {error && (
        <div className="mb-5">
          <ErrorBanner message={error} onDismiss={() => setError('')} />
        </div>
      )}
      {notice && (
        <div className="mb-5 flex items-center gap-2.5 rounded-xl border border-[#1E8E5A]/40 bg-[#171717] px-4 py-3 text-sm text-[#B0B0B0] shadow-luxury">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[#22c55e]" />
          <span>{notice}</span>
        </div>
      )}

      {loading ? (
        <LoadingSpinner label="Loading scan image and inventory..." />
      ) : !scan ? (
        <EmptyState
          icon={ScanSearch}
          title="Scan unavailable"
          description="We could not find or load this refrigerator scan."
          actionLabel="Upload New Scan"
          actionTo="/scan"
        />
      ) : (
        <>
          <div className="grid gap-6 lg:grid-cols-12">
            <div className="space-y-4 lg:col-span-8">
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-white/10 bg-[#171717] p-3.5 shadow-luxury">
                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    onClick={() => setDrawMode(false)}
                    className={`inline-flex items-center gap-1.5 rounded-full px-4 py-2 text-xs font-semibold uppercase tracking-[0.12em] transition ${
                      !drawMode
                        ? 'bg-[#A31C1B] text-white shadow-crimson'
                        : 'border border-white/15 bg-[#06110C] text-[#B0B0B0] hover:border-white/30 hover:text-white'
                    }`}
                  >
                    <MousePointer className="h-3.5 w-3.5" />
                    Select / Move / Resize
                  </button>
                  <button
                    type="button"
                    onClick={() => setDrawMode(true)}
                    className={`inline-flex items-center gap-1.5 rounded-full px-4 py-2 text-xs font-semibold uppercase tracking-[0.12em] transition ${
                      drawMode
                        ? 'bg-[#A31C1B] text-white shadow-crimson'
                        : 'border border-white/15 bg-[#06110C] text-[#B0B0B0] hover:border-white/30 hover:text-white'
                    }`}
                  >
                    <PlusSquare className="h-3.5 w-3.5" />
                    Draw New Box
                  </button>
                </div>

                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    disabled={rescanning}
                    onClick={handleRescanImage}
                    className="inline-flex items-center gap-1.5 rounded-full border border-white/15 bg-[#06110C] px-4 py-2 text-xs font-semibold uppercase tracking-[0.12em] text-white transition hover:border-[#A31C1B] disabled:opacity-40"
                  >
                    {rescanning ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <RefreshCw className="h-3.5 w-3.5 text-[#A31C1B]" />
                    )}
                    Rescan Image
                  </button>
                  <button
                    type="button"
                    disabled={verifyingUncertain}
                    onClick={handleVerifyUncertainWithAI}
                    className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/50 bg-amber-500/15 px-4 py-2 text-xs font-semibold uppercase tracking-[0.12em] text-amber-200 transition hover:bg-amber-500 hover:text-[#06110C] disabled:opacity-40"
                  >
                    {verifyingUncertain ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Sparkles className="h-3.5 w-3.5" />
                    )}
                    {uncertainItems.length > 0
                      ? `Verify & Find Missed (${uncertainItems.length})`
                      : 'Find Missed Items'}
                  </button>
                  <button
                    type="button"
                    disabled={!selectedBox?.bbox || analyzingCrop}
                    onClick={handleAnalyzeSelectedRegion}
                    className="inline-flex items-center gap-1.5 rounded-full bg-[#A31C1B] px-4 py-2 text-xs font-semibold uppercase tracking-[0.12em] text-white shadow-crimson transition hover:bg-[#BE2322] disabled:cursor-not-allowed disabled:opacity-40"
                  >
                    {analyzingCrop ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <ScanSearch className="h-3.5 w-3.5" />
                    )}
                    Analyze Selected Region
                  </button>

                  <button
                    type="button"
                    disabled={!selectedBox}
                    onClick={() => selectedBox && handleDeleteBox(selectedBox.id)}
                    className="inline-flex items-center gap-1.5 rounded-full border border-[#A31C1B]/45 bg-[#A31C1B]/10 px-4 py-2 text-xs font-semibold uppercase tracking-[0.12em] text-[#F28B8A] transition hover:bg-[#A31C1B]/25 hover:text-white disabled:cursor-not-allowed disabled:opacity-40"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                    Delete Box
                  </button>
                </div>
              </div>

              {imageUrl && (
                <div ref={photoRef} className="space-y-2">
                  <div className="flex flex-wrap items-center gap-3 text-xs font-medium">
                    <span aria-live="polite" className="flex items-center gap-2 text-neutral-200">
                      <span aria-hidden="true" className={`h-2 w-2 rounded-full ${uncertainItems.length ? 'bg-amber-400' : 'bg-emerald-400'}`} />
                      {uncertainItems.length} to review
                    </span>
                    {uncertainItems.length > 0 && (
                      <button
                        type="button"
                        className="rounded-lg border border-amber-400/30 px-3 py-2 text-amber-200 hover:bg-amber-400/10"
                        onClick={() => {
                          const current = uncertainItems.findIndex((item) => item.id === selectedId)
                          selectRegion(uncertainItems[(current + 1) % uncertainItems.length].id)
                        }}
                      >
                        Next review
                      </button>
                    )}
                    <button
                      type="button"
                      disabled={showLabels && !selectedBox?.bbox}
                      className="ml-auto rounded-lg border border-white/15 px-3 py-2 text-white hover:bg-white/10 disabled:opacity-50"
                      onClick={() => setShowLabels((visible) => !visible)}
                    >
                      {showLabels ? 'Selected only' : 'Show labels'}
                    </button>
                  </div>
                  <InteractiveBBoxCanvas
                    imageUrl={imageUrl}
                    originalWidth={scan.image_width}
                    originalHeight={scan.image_height}
                    boxes={allBoxes}
                    selectedId={selectedId}
                    drawMode={drawMode}
                    showLabels={showLabels || !selectedBox?.bbox}
                    onSelectBox={selectRegion}
                    onChangeBoxBBox={handleChangeBoxBBox}
                    onCommitBoxBBox={handleCommitBoxBBox}
                    onCreateDraftBox={handleCreateDraftBox}
                  />
                </div>
              )}
            </div>

            <aside className="space-y-4 lg:col-span-4">
              <div className="rounded-2xl border border-white/10 bg-[#171717] p-6 shadow-luxury">
                <h2 className="mt-1 font-display text-2xl font-semibold text-white">
                  Selected ingredient
                </h2>
                {selectedBox ? (
                  <div className="mt-5 space-y-4">
                    {selectedBox.bbox && (
                      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-white/10 bg-[#06110C] px-3.5 py-2.5 font-mono text-[11px] text-[#B0B0B0]">
                        <strong className="text-white">
                          {selectedBox.id === 'draft'
                            ? 'New selection'
                            : labelEdited || selectedBox.source === 'manual'
                              ? 'Manual label'
                              : Number.isFinite(score)
                                ? `${Math.round(score * 100)}% confidence`
                                : 'No score for this label'}
                        </strong>
                        <span
                          className={`rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase ${
                            selectedBox.is_rejected
                              ? 'bg-rose-500/20 text-rose-300'
                              : selectedBox.is_confirmed
                                ? 'bg-[#1E8E5A]/20 text-emerald-300'
                                : selectedBox.is_uncertain
                                  ? 'bg-amber-500/20 text-amber-300'
                                  : 'bg-white/10 text-white'
                          }`}
                        >
                          {selectedBox.verification_status ||
                            (selectedBox.is_rejected
                              ? 'Rejected'
                              : selectedBox.is_confirmed
                                ? 'User Confirmed'
                                : selectedBox.is_uncertain
                                  ? 'Needs Verification'
                                  : 'Detected')}
                        </span>
                      </div>
                    )}
                    {needsReview(selectedBox) && !labelEdited && (
                      <p className="text-sm leading-relaxed text-amber-100">
                        {selectedBox.raw_label?.includes('(conflict:')
                          ? 'The models disagree about this item. Check the highlighted area.'
                          : !Number.isFinite(score) && selectedBox.source !== 'manual'
                            ? 'The suggested name has no reliable score. Confirm or correct it below.'
                            : 'Check the highlighted item and correct its name if needed.'}
                      </p>
                    )}
                    <div>
                      <label
                        htmlFor="selected-label"
                        className="block text-[11px] font-semibold uppercase tracking-[0.14em] text-[#B0B0B0]"
                      >
                        Ingredient Name
                      </label>
                      <input
                        id="selected-label"
                        type="text"
                        value={draftLabel}
                        onChange={(e) => setDraftLabel(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter') {
                            e.preventDefault()
                            handleSaveManualOrConfirm()
                          }
                        }}
                        placeholder="e.g., tomato, milk, paneer"
                        className="mt-2 w-full rounded-xl border border-white/15 bg-[#06110C] px-3.5 py-2.5 text-sm text-white placeholder:text-white/30 outline-none transition focus:border-[#A31C1B] focus:ring-2 focus:ring-[#A31C1B]/30"
                      />
                    </div>
                    <div className="flex gap-2">
                      <button
                        type="button"
                        onClick={handleSaveManualOrConfirm}
                        className="inline-flex flex-1 items-center justify-center gap-2 rounded-full bg-[#A31C1B] px-4 py-2.5 text-xs font-semibold uppercase tracking-[0.14em] text-white shadow-crimson transition hover:bg-[#BE2322]"
                      >
                        <Check className="h-3.5 w-3.5" />
                        Confirm &amp; Save Label
                      </button>
                      {selectedBox.id !== 'draft' && (
                        <button
                          type="button"
                          onClick={() =>
                            handleUpdateIngredient(selectedBox.id, {
                              is_rejected: !selectedBox.is_rejected,
                              is_confirmed: false,
                              is_uncertain: false,
                            })
                          }
                          className="inline-flex items-center justify-center gap-1.5 rounded-full border border-rose-500/40 bg-rose-500/10 px-3.5 py-2.5 text-xs font-semibold uppercase tracking-[0.12em] text-rose-200 transition hover:bg-rose-500/25"
                        >
                          <Ban className="h-3.5 w-3.5" />
                          {selectedBox.is_rejected ? 'Restore' : 'Reject'}
                        </button>
                      )}
                    </div>
                    {cropResult && (
                      <div className="rounded-xl border border-white/10 bg-[#06110C] p-3.5 text-xs text-[#B0B0B0]">
                        <p className="font-semibold text-white">
                          Crop Analysis ({cropResult.crop_width}×{cropResult.crop_height}px)
                        </p>
                        <p className="mt-1">
                          {cropResult.detected && cropResult.top_detection
                            ? `Top match is ${cropResult.top_detection.name}`
                            : 'No supported ingredient detected in crop.'}
                        </p>
                      </div>
                    )}
                  </div>
                ) : (
                  <p className="mt-3 text-xs leading-relaxed text-[#B0B0B0]">
                    Click a rectangle on the image or draw a new box to inspect a region.
                  </p>
                )}
              </div>
            </aside>
          </div>

          <EditableInventoryPanel
            scanId={scanId}
            ingredients={scan.ingredients || []}
            pantryItems={pantryItems}
            onLocateIngredient={(id) => {
              selectRegion(id)
              photoRef.current?.scrollIntoView({ block: 'center' })
            }}
            onUpdateIngredient={handleUpdateIngredient}
            onDeleteIngredient={handleDeleteBox}
            onAddManualIngredient={handleAddManualIngredient}
            onConfirmAll={handleConfirmAll}
            onAddPantryItem={handleAddPantry}
            onTogglePantryItem={handleTogglePantry}
            onDeletePantryItem={handleDeletePantry}
          />
        </>
      )}
    </AppLayout>
  )
}
