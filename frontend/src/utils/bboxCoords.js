/**
 * Pure coordinate transformation utilities separating frontend display pixels
 * from original backend image coordinates `[x_min, y_min, x_max, y_max]`.
 */

export const MIN_ORIGINAL_CROP_SIZE = 16

/**
 * Clamp `[xMin, yMin, xMax, yMax]` inside `[0, 0, maxWidth, maxHeight]`
 * while enforcing minimum box dimensions.
 */
export function clampBBoxToBounds(bbox, maxWidth, maxHeight, minSize = MIN_ORIGINAL_CROP_SIZE) {
  if (!bbox || maxWidth <= 0 || maxHeight <= 0) {
    return [0, 0, minSize, minSize]
  }
  const safeMin = Math.min(minSize, maxWidth, maxHeight)
  let [x1, y1, x2, y2] = bbox

  x1 = Math.max(0, Math.min(x1, maxWidth - safeMin))
  y1 = Math.max(0, Math.min(y1, maxHeight - safeMin))
  x2 = Math.max(x1 + safeMin, Math.min(x2, maxWidth))
  y2 = Math.max(y1 + safeMin, Math.min(y2, maxHeight))

  return [
    Math.round(x1 * 100) / 100,
    Math.round(y1 * 100) / 100,
    Math.round(x2 * 100) / 100,
    Math.round(y2 * 100) / 100,
  ]
}

/**
 * Convert original image coordinates `[xMin, yMin, xMax, yMax]`
 * to rendered display rectangle `{ left, top, width, height }`.
 */
export function originalToDisplayRect(bbox, displaySize, originalSize) {
  if (
    !bbox ||
    !displaySize?.width ||
    !displaySize?.height ||
    !originalSize?.width ||
    !originalSize?.height
  ) {
    return { left: 0, top: 0, width: 0, height: 0 }
  }

  const scaleX = displaySize.width / originalSize.width
  const scaleY = displaySize.height / originalSize.height
  const [x1, y1, x2, y2] = bbox

  return {
    left: x1 * scaleX,
    top: y1 * scaleY,
    width: Math.max(0, (x2 - x1) * scaleX),
    height: Math.max(0, (y2 - y1) * scaleY),
  }
}

/**
 * Convert rendered display rectangle `{ left, top, width, height }`
 * into clamped original image coordinates `[xMin, yMin, xMax, yMax]`.
 */
export function displayRectToOriginalBBox(rect, displaySize, originalSize) {
  if (
    !displaySize?.width ||
    !displaySize?.height ||
    !originalSize?.width ||
    !originalSize?.height
  ) {
    return null
  }

  const scaleX = originalSize.width / displaySize.width
  const scaleY = originalSize.height / displaySize.height

  const raw = [
    rect.left * scaleX,
    rect.top * scaleY,
    (rect.left + rect.width) * scaleX,
    (rect.top + rect.height) * scaleY,
  ]
  return clampBBoxToBounds(raw, originalSize.width, originalSize.height)
}

export function isValidOriginalBBox(bbox, originalWidth, originalHeight, minSize = MIN_ORIGINAL_CROP_SIZE) {
  if (!Array.isArray(bbox) || bbox.length !== 4) return false
  const [x1, y1, x2, y2] = bbox
  if ([x1, y1, x2, y2].some((v) => typeof v !== 'number' || Number.isNaN(v))) {
    return false
  }
  return (
    x1 >= 0 &&
    y1 >= 0 &&
    x2 <= originalWidth &&
    y2 <= originalHeight &&
    x2 - x1 >= minSize &&
    y2 - y1 >= minSize
  )
}

function rectsOverlap(a, b, pad = 2) {
  return !(
    a.left + a.width + pad <= b.left ||
    b.left + b.width + pad <= a.left ||
    a.top + a.height + pad <= b.top ||
    b.top + b.height + pad <= a.top
  )
}

function intersectionArea(a, b) {
  const xOverlap = Math.max(0, Math.min(a.left + a.width, b.left + b.width) - Math.max(a.left, b.left))
  const yOverlap = Math.max(0, Math.min(a.top + a.height, b.top + b.height) - Math.max(a.top, b.top))
  return xOverlap * yOverlap
}

function rectEdgeDistance(pill, boxRect) {
  const dx = Math.max(0, boxRect.left - (pill.left + pill.width), pill.left - (boxRect.left + boxRect.width))
  const dy = Math.max(0, boxRect.top - (pill.top + pill.height), pill.top - (boxRect.top + boxRect.height))
  return Math.hypot(dx, dy)
}

export function needsReview(box) {
  return Boolean(box.is_uncertain && !box.is_confirmed && !box.is_rejected && box.id !== 'draft')
}

/**
 * Compute non-overlapping label pill positions clamped strictly within image boundaries,
 * avoiding both sibling label pills and other ingredient box interiors.
 */
export function computeNonOverlappingLabelLayouts(
  boxes,
  displaySize,
  originalSize,
  selectedId = null
) {
  if (!displaySize?.width || !displaySize?.height || !Array.isArray(boxes)) {
    return {}
  }

  const maxW = displaySize.width
  const maxH = displaySize.height
  if (maxW < 30 || maxH < 26) return {}
  const validBoxes = boxes.filter((b) =>
    Array.isArray(b.bbox) && b.bbox.length === 4 && (!b.is_rejected || b.id === selectedId)
  )
  const boxDisplayRects = validBoxes.map((b) => ({
    id: b.id,
    rect: originalToDisplayRect(b.bbox, displaySize, originalSize),
  }))

  const ordered = [...validBoxes].sort((a, b) => {
    if (a.id === selectedId) return -1
    if (b.id === selectedId) return 1
    if (Boolean(a.is_confirmed) !== Boolean(b.is_confirmed)) {
      return a.is_confirmed ? -1 : 1
    }
    return (b.confidence || 0) - (a.confidence || 0)
  })

  // Give distinct foods priority over multiple instances of the same food.
  const firstByName = new Map()
  for (const box of ordered) {
    if (!firstByName.has(box.name)) firstByName.set(box.name, box)
  }
  const repeats = ordered.filter((b) => firstByName.get(b.name) !== b)
  const placed = []
  // Reserve most of the photo for the actual food, even on a narrow screen.
  const areaBudget = maxW * maxH * 0.14
  let covered = 0
  const layoutById = {}
  const pillH = 22

  for (const box of [...firstByName.values(), ...repeats]) {
    const rect = originalToDisplayRect(box.bbox, displaySize, originalSize)
    const labelText = (box.name || 'Item').replace(/\s*\(verify label\)$/i, '')
    const review = needsReview(box)
    const pillW = Math.min(maxW - 4, Math.ceil(labelText.length * 6.5) + 16 + (review ? 12 : 0))
    if (box.id !== selectedId && covered + pillW * pillH > areaBudget) continue
    const clampX = (x) => Math.max(2, Math.min(maxW - pillW - 2, x))
    const clampY = (y) => Math.max(2, Math.min(maxH - pillH - 2, y))

    const rawCandidates = []
    const baseLeft = clampX(rect.left)
    const rightAlignedLeft = clampX(rect.left + rect.width - pillW)

    // Priority positions: exterior edges first (above, below, right, left), then corner shifts & inside fallback
    if (rect.top - pillH - 4 >= 2) {
      rawCandidates.push({ left: baseLeft, top: rect.top - pillH - 4 })
      rawCandidates.push({ left: rightAlignedLeft, top: rect.top - pillH - 4 })
    }
    if (rect.top + rect.height + 4 + pillH <= maxH - 2) {
      rawCandidates.push({ left: baseLeft, top: rect.top + rect.height + 4 })
      rawCandidates.push({ left: rightAlignedLeft, top: rect.top + rect.height + 4 })
    }
    if (rect.left + rect.width + 4 + pillW <= maxW - 2) {
      rawCandidates.push({ left: rect.left + rect.width + 4, top: clampY(rect.top) })
      rawCandidates.push({ left: rect.left + rect.width + 4, top: clampY(rect.top + rect.height - pillH) })
    }
    if (rect.left - 4 - pillW >= 2) {
      rawCandidates.push({ left: rect.left - 4 - pillW, top: clampY(rect.top) })
      rawCandidates.push({ left: rect.left - 4 - pillW, top: clampY(rect.top + rect.height - pillH) })
    }
    rawCandidates.push({ left: baseLeft, top: clampY(rect.top + 3) })

    // Keep nudge steps near the owning box so labels never drift far onto empty fridge shelves
    for (let step = 1; step <= 3; step += 1) {
      const dy = step * (pillH + 3)
      rawCandidates.push({ left: baseLeft, top: clampY(rect.top - pillH - 4 - dy) })
      rawCandidates.push({ left: baseLeft, top: clampY(rect.top + rect.height + 4 + dy) })
      rawCandidates.push({ left: baseLeft, top: clampY(rect.top + 3 + dy) })
      rawCandidates.push({ left: clampX(rect.left + step * 32), top: clampY(rect.top - pillH - 4) })
      rawCandidates.push({ left: clampX(rect.left - step * 32), top: clampY(rect.top - pillH - 4) })
      rawCandidates.push({ left: clampX(rect.left + step * 32), top: clampY(rect.top + 3) })
      rawCandidates.push({ left: clampX(rect.left - step * 32), top: clampY(rect.top + 3) })
    }

    const seen = new Set()
    const uniqueCandidates = []
    for (const c of rawCandidates) {
      const key = `${Math.round(c.left)}_${Math.round(c.top)}`
      if (!seen.has(key)) {
        seen.add(key)
        uniqueCandidates.push(c)
      }
    }

    const nonPillOverlapping = uniqueCandidates.filter((cand) => {
      const probe = { left: cand.left, top: cand.top, width: pillW, height: pillH }
      return !placed.some((existing) => rectsOverlap(probe, existing))
    })

    let chosen = null
    let bestScore = Number.POSITIVE_INFINITY
    const idealTop = clampY(rect.top - pillH - 4)

    for (const cand of nonPillOverlapping) {
      const probe = { left: cand.left, top: cand.top, width: pillW, height: pillH }
      let otherBoxArea = 0
      let ownBoxArea = 0
      for (const entry of boxDisplayRects) {
        const area = intersectionArea(probe, entry.rect)
        if (entry.id === box.id) {
          ownBoxArea += area
        } else {
          otherBoxArea += area
        }
      }
      const gap = rectEdgeDistance(probe, rect)
      if (gap > 10 && box.id !== selectedId) continue
      const topBias = Math.abs(cand.top - idealTop) * 0.08
      const score = otherBoxArea * 2.5 + ownBoxArea * 0.5 + gap * 12.0 + topBias
      if (score < bestScore) {
        bestScore = score
        chosen = cand
      }
    }

    // Never fall back to colliding labels. The box and inventory stay selectable.
    if (!chosen) continue
    covered += pillW * pillH
    const finalRect = { left: chosen.left, top: chosen.top, width: pillW, height: pillH }
    placed.push(finalRect)
    layoutById[box.id] = {
      left: finalRect.left,
      top: finalRect.top,
      maxWidth: pillW,
      labelText,
      needsReview: review,
    }
  }

  return layoutById
}
