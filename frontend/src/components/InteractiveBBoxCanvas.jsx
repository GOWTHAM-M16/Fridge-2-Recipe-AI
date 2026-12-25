import { useEffect, useRef, useState } from 'react'
import {
  clampBBoxToBounds,
  computeNonOverlappingLabelLayouts,
  displayRectToOriginalBBox,
  originalToDisplayRect,
} from '../utils/bboxCoords'

const HANDLES = ['nw', 'ne', 'sw', 'se']

export default function InteractiveBBoxCanvas({
  imageUrl,
  originalWidth,
  originalHeight,
  boxes,
  selectedId,
  drawMode,
  onSelectBox,
  onChangeBoxBBox,
  onCommitBoxBBox,
  onCreateDraftBox,
}) {
  const containerRef = useRef(null)
  const imgRef = useRef(null)
  const [displaySize, setDisplaySize] = useState({ width: 0, height: 0 })
  const [interaction, setInteraction] = useState(null)
  const [drawingRect, setDrawingRect] = useState(null)

  useEffect(() => {
    const imgEl = imgRef.current
    if (!imgEl) return

    function measure() {
      const el = imgRef.current
      if (!el || !el.complete || !el.naturalWidth) return
      const rect = el.getBoundingClientRect()
      if (rect.width > 0 && rect.height > 0) {
        setDisplaySize({ width: rect.width, height: rect.height })
      }
    }

    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(imgEl)
    window.addEventListener('resize', measure)
    return () => {
      observer.disconnect()
      window.removeEventListener('resize', measure)
    }
  }, [imageUrl])

  function getRelativePoint(clientX, clientY) {
    const imgEl = imgRef.current
    if (!imgEl) return { x: 0, y: 0 }
    const rect = imgEl.getBoundingClientRect()
    return {
      x: Math.max(0, Math.min(rect.width, clientX - rect.left)),
      y: Math.max(0, Math.min(rect.height, clientY - rect.top)),
    }
  }

  function handleCanvasPointerDown(e) {
    if (!drawMode || displaySize.width === 0) return
    e.preventDefault()
    const pt = getRelativePoint(e.clientX, e.clientY)
    setInteraction({
      mode: 'draw',
      startX: pt.x,
      startY: pt.y,
    })
    setDrawingRect({ left: pt.x, top: pt.y, width: 0, height: 0 })
  }

  function startBoxMove(e, box) {
    if (drawMode || !box.bbox) return
    e.stopPropagation()
    e.preventDefault()
    onSelectBox(box.id)
    const pt = getRelativePoint(e.clientX, e.clientY)
    setInteraction({
      mode: 'move',
      boxId: box.id,
      startX: pt.x,
      startY: pt.y,
      initialBBox: [...box.bbox],
      latestBBox: [...box.bbox],
    })
  }

  function startBoxResize(e, box, handle) {
    if (drawMode || !box.bbox) return
    e.stopPropagation()
    e.preventDefault()
    onSelectBox(box.id)
    const pt = getRelativePoint(e.clientX, e.clientY)
    setInteraction({
      mode: 'resize',
      handle,
      boxId: box.id,
      startX: pt.x,
      startY: pt.y,
      initialBBox: [...box.bbox],
      latestBBox: [...box.bbox],
    })
  }

  useEffect(() => {
    if (!interaction) return

    function handlePointerMove(e) {
      const pt = getRelativePoint(e.clientX, e.clientY)

      if (interaction.mode === 'draw') {
        const left = Math.min(interaction.startX, pt.x)
        const top = Math.min(interaction.startY, pt.y)
        const width = Math.abs(pt.x - interaction.startX)
        const height = Math.abs(pt.y - interaction.startY)
        setDrawingRect({ left, top, width, height })
        return
      }

      if (!displaySize.width || !displaySize.height) return
      const scaleX = originalWidth / displaySize.width
      const scaleY = originalHeight / displaySize.height
      const dxOrig = (pt.x - interaction.startX) * scaleX
      const dyOrig = (pt.y - interaction.startY) * scaleY

      const [ix1, iy1, ix2, iy2] = interaction.initialBBox
      let next = [ix1, iy1, ix2, iy2]

      if (interaction.mode === 'move') {
        const boxW = ix2 - ix1
        const boxH = iy2 - iy1
        const nx1 = Math.max(0, Math.min(originalWidth - boxW, ix1 + dxOrig))
        const ny1 = Math.max(0, Math.min(originalHeight - boxH, iy1 + dyOrig))
        next = clampBBoxToBounds([nx1, ny1, nx1 + boxW, ny1 + boxH], originalWidth, originalHeight)
      } else if (interaction.mode === 'resize') {
        let [nx1, ny1, nx2, ny2] = [ix1, iy1, ix2, iy2]
        if (interaction.handle.includes('w')) nx1 = Math.min(ix2 - 16, Math.max(0, ix1 + dxOrig))
        if (interaction.handle.includes('e'))
          nx2 = Math.max(ix1 + 16, Math.min(originalWidth, ix2 + dxOrig))
        if (interaction.handle.includes('n')) ny1 = Math.min(iy2 - 16, Math.max(0, iy1 + dyOrig))
        if (interaction.handle.includes('s'))
          ny2 = Math.max(iy1 + 16, Math.min(originalHeight, iy2 + dyOrig))
        next = clampBBoxToBounds([nx1, ny1, nx2, ny2], originalWidth, originalHeight)
      }

      interaction.latestBBox = next
      onChangeBoxBBox(interaction.boxId, next)
    }

    function handlePointerUp() {
      if (interaction.mode === 'draw' && drawingRect) {
        if (drawingRect.width >= 8 && drawingRect.height >= 8) {
          const origBBox = displayRectToOriginalBBox(
            drawingRect,
            displaySize,
            { width: originalWidth, height: originalHeight }
          )
          if (origBBox) {
            onCreateDraftBox(origBBox)
          }
        }
        setDrawingRect(null)
      } else if (
        (interaction.mode === 'move' || interaction.mode === 'resize') &&
        interaction.latestBBox
      ) {
        onCommitBoxBBox?.(interaction.boxId, interaction.latestBBox)
      }
      setInteraction(null)
    }

    window.addEventListener('pointermove', handlePointerMove)
    window.addEventListener('pointerup', handlePointerUp)
    return () => {
      window.removeEventListener('pointermove', handlePointerMove)
      window.removeEventListener('pointerup', handlePointerUp)
    }
  }, [
    interaction,
    drawingRect,
    displaySize,
    originalWidth,
    originalHeight,
    onChangeBoxBBox,
    onCommitBoxBBox,
    onCreateDraftBox,
  ])

  const originalSize = { width: originalWidth, height: originalHeight }
  const labelLayouts = computeNonOverlappingLabelLayouts(
    boxes,
    displaySize,
    originalSize,
    selectedId
  )

  return (
    <div
      ref={containerRef}
      className="relative inline-block w-full select-none overflow-hidden rounded-2xl border border-white/10 bg-[#06110C] p-2 shadow-luxury"
    >
      <div
        className={`relative mx-auto w-fit overflow-hidden rounded-xl ${
          drawMode ? 'cursor-crosshair' : 'cursor-default'
        }`}
        onPointerDown={handleCanvasPointerDown}
      >
        <img
          ref={imgRef}
          src={imageUrl}
          alt="Refrigerator scan"
          draggable={false}
          onLoad={() => {
            if (imgRef.current) {
              const r = imgRef.current.getBoundingClientRect()
              setDisplaySize({ width: r.width, height: r.height })
            }
          }}
          className="block max-h-[540px] w-auto max-w-full object-contain"
        />

        {boxes.map((box) => {
          if (!box.bbox) return null
          const rect = originalToDisplayRect(box.bbox, displaySize, originalSize)
          const isSelected = box.id === selectedId
          const isRejected = Boolean(box.is_rejected)
          const needsVerify = box.is_uncertain && !box.is_confirmed && !isRejected

          const borderClass = isSelected
            ? 'border-[#A31C1B] bg-[#A31C1B]/20 ring-2 ring-white/85 shadow-[0_0_20px_rgba(163,28,27,0.55)] z-20'
            : isRejected
              ? 'border-dashed border-neutral-500/75 bg-neutral-900/35 opacity-55 z-0'
              : box.is_confirmed
                ? 'border-[#22c55e] bg-[#1E8E5A]/15 z-10'
                : needsVerify
                  ? 'border-dashed border-[#F59E0B] bg-[#F59E0B]/10 z-10'
                  : 'border-[#A31C1B]/90 bg-[#A31C1B]/12 z-10'

          return (
            <div
              key={box.id}
              onPointerDown={(e) => startBoxMove(e, box)}
              style={{
                left: `${rect.left}px`,
                top: `${rect.top}px`,
                width: `${rect.width}px`,
                height: `${rect.height}px`,
              }}
              className={`absolute border-2 transition-colors ${borderClass} ${
                drawMode ? 'pointer-events-none' : 'cursor-move'
              }`}
            >
              {isSelected &&
                !drawMode &&
                HANDLES.map((handle) => {
                  const posClass = {
                    nw: '-left-1.5 -top-1.5 cursor-nwse-resize',
                    ne: '-right-1.5 -top-1.5 cursor-nesw-resize',
                    sw: '-bottom-1.5 -left-1.5 cursor-nesw-resize',
                    se: '-bottom-1.5 -right-1.5 cursor-nwse-resize',
                  }[handle]
                  return (
                    <span
                      key={handle}
                      onPointerDown={(e) => startBoxResize(e, box, handle)}
                      className={`absolute h-3 w-3 rounded-sm border border-[#A31C1B] bg-white shadow ${posClass}`}
                    />
                  )
                })}
            </div>
          )
        })}

        {boxes.map((box) => {
          const layout = labelLayouts[box.id]
          if (!layout) return null
          const isSelected = box.id === selectedId
          const isRejected = Boolean(box.is_rejected)
          const needsVerify = box.is_uncertain && !box.is_confirmed && !isRejected

          const labelBg = isSelected
            ? 'bg-[#A31C1B] text-white z-30'
            : isRejected
              ? 'bg-neutral-800/90 text-neutral-400 border border-neutral-600 line-through opacity-75 z-10'
              : box.is_confirmed
                ? 'bg-[#1E8E5A] text-white z-20'
                : needsVerify
                  ? 'bg-[#78350F]/95 text-[#FEF3C7] border border-[#F59E0B] z-20'
                  : 'bg-[#171717]/95 text-white border border-[#A31C1B] z-20'

          return (
            <button
              key={`label-${box.id}`}
              type="button"
              onClick={(e) => {
                e.stopPropagation()
                onSelectBox(box.id)
              }}
              style={{
                left: `${layout.left}px`,
                top: `${layout.top}px`,
                maxWidth: `${layout.maxWidth}px`,
              }}
              className={`absolute truncate rounded px-2 py-0.5 font-mono text-[10px] font-semibold leading-tight tracking-wide shadow transition ${labelBg} ${
                drawMode ? 'pointer-events-none' : 'cursor-pointer'
              }`}
            >
              {layout.labelText}
            </button>
          )
        })}

        {drawingRect && (
          <div
            style={{
              left: `${drawingRect.left}px`,
              top: `${drawingRect.top}px`,
              width: `${drawingRect.width}px`,
              height: `${drawingRect.height}px`,
            }}
            className="pointer-events-none absolute border-2 border-dashed border-[#A31C1B] bg-[#A31C1B]/20"
          />
        )}
      </div>
    </div>
  )
}
