import assert from 'node:assert/strict'
import test from 'node:test'
import {
  clampBBoxToBounds,
  computeNonOverlappingLabelLayouts,
  displayRectToOriginalBBox,
  isValidOriginalBBox,
  originalToDisplayRect,
} from '../../frontend/src/utils/bboxCoords.js'

test('displayRectToOriginalBBox scales displayed rect accurately to original image coords', () => {
  const displaySize = { width: 400, height: 300 }
  const originalSize = { width: 1200, height: 900 }
  const displayRect = { left: 50, top: 25, width: 100, height: 75 }

  const orig = displayRectToOriginalBBox(displayRect, displaySize, originalSize)
  assert.deepEqual(orig, [150, 75, 450, 300])
})

test('originalToDisplayRect scales original bbox to rendered display dimensions', () => {
  const displaySize = { width: 400, height: 300 }
  const originalSize = { width: 1200, height: 900 }
  const rect = originalToDisplayRect([150, 75, 450, 300], displaySize, originalSize)

  assert.deepEqual(rect, { left: 50, top: 25, width: 100, height: 75 })
})

test('clampBBoxToBounds prevents out-of-image and undersized boxes', () => {
  const clamped = clampBBoxToBounds([-20, -10, 650, 500], 640, 480, 16)
  assert.deepEqual(clamped, [0, 0, 640, 480])

  const tooSmall = clampBBoxToBounds([100, 100, 104, 105], 640, 480, 16)
  assert.equal(tooSmall[2] - tooSmall[0], 16)
  assert.equal(tooSmall[3] - tooSmall[1], 16)
})

test('isValidOriginalBBox rejects out-of-bounds and tiny boxes', () => {
  assert.equal(isValidOriginalBBox([10, 10, 100, 100], 640, 480), true)
  assert.equal(isValidOriginalBBox([10, 10, 700, 100], 640, 480), false)
  assert.equal(isValidOriginalBBox([10, 10, 18, 18], 640, 480), false)
})

test('computeNonOverlappingLabelLayouts keeps labels inside image bounds and avoids collisions', () => {
  const displaySize = { width: 500, height: 400 }
  const originalSize = { width: 500, height: 400 }
  const boxes = [
    { id: 1, name: 'apple', confidence: 0.94, bbox: [10, 2, 120, 80], is_confirmed: false, is_uncertain: false },
    { id: 2, name: 'tomato', confidence: 0.56, bbox: [12, 4, 125, 85], is_confirmed: false, is_uncertain: true },
    { id: 3, name: 'orange', confidence: 0.88, bbox: [420, 350, 498, 398], is_confirmed: true, is_uncertain: false },
  ]
  const layouts = computeNonOverlappingLabelLayouts(boxes, displaySize, originalSize, 1)
  const rects = Object.values(layouts)
  assert.equal(rects.length, 3)
  assert.equal(layouts[2].labelText, 'tomato')
  assert.equal(layouts[2].needsReview, true)
  assert.equal(layouts[1].needsReview, false)

  for (const r of rects) {
    assert.ok(r.left >= 0 && r.left + r.maxWidth <= displaySize.width)
    assert.ok(r.top >= 0 && r.top + 22 <= displaySize.height)
  }

  // Labels 1 and 2 must not overlap even though their boxes almost completely overlap
  const a = rects[0]
  const b = rects[1]
  const overlaps = !(
    a.left + a.maxWidth <= b.left ||
    b.left + b.maxWidth <= a.left ||
    a.top + 22 <= b.top ||
    b.top + 22 <= a.top
  )
  assert.equal(overlaps, false)
})

test('computeNonOverlappingLabelLayouts avoids placing label inside stacked neighbor box and preserves round-trip scaling', () => {
  const displaySize = { width: 500, height: 333 }
  const originalSize = { width: 500, height: 333 }
  const boxes = [
    { id: 10, name: 'tomato', confidence: 0.93, bbox: [150, 170, 218, 235], is_confirmed: false, is_uncertain: false },
    { id: 11, name: 'tomato', confidence: 0.91, bbox: [153, 227, 229, 305], is_confirmed: false, is_uncertain: false },
  ]
  const layouts = computeNonOverlappingLabelLayouts(boxes, displaySize, originalSize, 10)
  const label11 = layouts[11]
  const box10Rect = originalToDisplayRect(boxes[0].bbox, displaySize, originalSize)
  const xOv = Math.max(0, Math.min(label11.left + label11.maxWidth, box10Rect.left + box10Rect.width) - Math.max(label11.left, box10Rect.left))
  const yOv = Math.max(0, Math.min(label11.top + 22, box10Rect.top + box10Rect.height) - Math.max(label11.top, box10Rect.top))
  assert.equal(xOv * yOv, 0)

  // Round-trip coordinate transform across stored 1920x1080 -> 480x270 display -> original
  const hiOrig = { width: 1920, height: 1080 }
  const hiDisp = { width: 480, height: 270 }
  const dRect = originalToDisplayRect([240, 180, 720, 540], hiDisp, hiOrig)
  assert.deepEqual(dRect, { left: 60, top: 45, width: 120, height: 90 })
  assert.deepEqual(displayRectToOriginalBBox(dRect, hiDisp, hiOrig), [240, 180, 720, 540])
})

test('computeNonOverlappingLabelLayouts keeps labels anchored near owning box instead of empty ceiling', () => {
  const displaySize = { width: 400, height: 600 }
  const originalSize = { width: 800, height: 1200 }
  // Simulate shelf box at y=220..360 with an overlapping pill just above it
  const boxes = [
    { id: 1, name: 'tomato', confidence: 0.71, bbox: [20, 380, 260, 440], is_confirmed: false, is_uncertain: false },
    { id: 2, name: 'broccoli', confidence: 0.66, bbox: [20, 440, 320, 720], is_confirmed: false, is_uncertain: false },
  ]
  const layouts = computeNonOverlappingLabelLayouts(boxes, displaySize, originalSize, null)
  const broccoliPill = layouts[2]
  const broccoliRect = originalToDisplayRect(boxes[1].bbox, displaySize, originalSize)
  assert.ok(broccoliPill.top >= broccoliRect.top - 90)
  assert.ok(broccoliPill.top <= broccoliRect.top + broccoliRect.height + 60)
})

test('crowded photos keep labels legible and promote the selected box at any size', () => {
  const original = { width: 740, height: 1024 }
  const boxes = Array.from({ length: 47 }, (_, i) => ({
    id: i + 1,
    name: i % 2 ? 'tomato' : 'red bell pepper',
    bbox: [20 + i, 270 + i, 186 + i, 420 + i],
    confidence: 0.93 - i / 100,
    is_uncertain: i > 20,
  }))
  for (const width of [220, 390, 740]) {
    const size = { width, height: Math.round(width * original.height / original.width) }
    const first = computeNonOverlappingLabelLayouts(boxes, size, original)
    const hidden = boxes.find((b) => b.is_uncertain && !first[b.id])
    assert.ok(hidden)
    const promoted = computeNonOverlappingLabelLayouts(boxes, size, original, hidden.id)
    assert.equal(promoted[hidden.id].labelText, hidden.name)
    assert.equal(promoted[hidden.id].needsReview, true)
    const rects = Object.values(promoted)
    for (const [index, a] of rects.entries()) {
      assert.ok(a.left >= 0 && a.left + a.maxWidth <= width)
      assert.ok(a.top >= 0 && a.top + 22 <= size.height)
      assert.doesNotMatch(a.labelText, /%|verification/i)
      for (const b of rects.slice(index + 1)) {
        assert.ok(a.left + a.maxWidth <= b.left || b.left + b.maxWidth <= a.left ||
          a.top + 22 <= b.top || b.top + 22 <= a.top)
      }
    }
  }
})
