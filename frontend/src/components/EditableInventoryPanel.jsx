import { useState } from 'react'
import { Check, CheckCheck, Plus, Trash2, UtensilsCrossed } from 'lucide-react'
import { Link } from 'react-router-dom'

export default function EditableInventoryPanel({
  scanId,
  ingredients,
  pantryItems,
  onUpdateIngredient,
  onLocateIngredient,
  onDeleteIngredient,
  onAddManualIngredient,
  onConfirmAll,
  onAddPantryItem,
  onTogglePantryItem,
  onDeletePantryItem,
}) {
  const [manualForm, setManualForm] = useState({ name: '', quantity: '', unit: '' })
  const [pantryForm, setPantryForm] = useState({ name: '', quantity: '', unit: '' })
  const [edits, setEdits] = useState({})

  const confirmedCount = ingredients.filter(
    (item) => item.is_confirmed && !item.is_rejected
  ).length
  const recognizedPendingIds = ingredients
    .filter((item) => !item.is_confirmed && !item.is_rejected && !item.is_uncertain)
    .map((item) => item.id)

  function getField(item, field) {
    return edits[item.id]?.[field] ?? (item[field] ?? '')
  }

  function setField(id, field, val) {
    setEdits((prev) => ({
      ...prev,
      [id]: { ...(prev[id] || {}), [field]: val },
    }))
  }

  function hasUnsavedRowChanges(item) {
    const patch = edits[item.id]
    if (!patch) return false
    const nextName = (patch.name ?? item.name).trim()
    const nextQty = patch.quantity ?? (item.quantity ?? '')
    const curQty = item.quantity ?? ''
    const nextUnit = (patch.unit ?? item.unit ?? '').trim()
    const curUnit = (item.unit ?? '').trim()
    return (
      nextName !== item.name ||
      String(nextQty) !== String(curQty) ||
      nextUnit !== curUnit
    )
  }

  async function saveRow(item, confirmOverride = null, rejectOverride = null) {
    const patch = edits[item.id] || {}
    const nextName = (patch.name ?? item.name).trim()
    if (!nextName) return
    const rawQty = patch.quantity ?? item.quantity
    const parsedQty = rawQty === '' || rawQty == null ? null : Number(rawQty)
    const qtyVal = parsedQty !== null && Number.isFinite(parsedQty) && parsedQty > 0 ? parsedQty : null
    const unitVal = (patch.unit ?? item.unit ?? '').trim() || null
    const nextRejected = rejectOverride !== null ? rejectOverride : Boolean(item.is_rejected)
    const nextConfirmed = nextRejected
      ? false
      : confirmOverride !== null
        ? confirmOverride
        : item.is_confirmed

    await onUpdateIngredient(item.id, {
      name: nextName,
      quantity: qtyVal,
      unit: unitVal,
      is_confirmed: nextConfirmed,
      is_uncertain: nextConfirmed || nextRejected ? false : item.is_uncertain,
      is_rejected: nextRejected,
    })
    setEdits((prev) => {
      if (!prev[item.id]) return prev
      const copy = { ...prev }
      delete copy[item.id]
      return copy
    })
  }

  async function submitManual(e) {
    e.preventDefault()
    if (!manualForm.name.trim()) return
    await onAddManualIngredient({
      name: manualForm.name.trim(),
      quantity: manualForm.quantity ? Number(manualForm.quantity) : null,
      unit: manualForm.unit.trim() || null,
      source: 'manual',
      is_confirmed: true,
    })
    setManualForm({ name: '', quantity: '', unit: '' })
  }

  async function submitPantry(e) {
    e.preventDefault()
    if (!pantryForm.name.trim()) return
    await onAddPantryItem({
      name: pantryForm.name.trim(),
      quantity: pantryForm.quantity ? Number(pantryForm.quantity) : null,
      unit: pantryForm.unit.trim() || null,
      is_available: true,
    })
    setPantryForm({ name: '', quantity: '', unit: '' })
  }

  return (
    <div className="mt-8 grid grid-cols-1 gap-6 lg:grid-cols-12">
      <section className="rounded-2xl border border-white/[0.08] bg-[#171717] p-4 shadow-luxury sm:p-6 lg:col-span-8">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-white/[0.08] pb-4">
          <div>
            <span className="eyebrow-label">Verified Stock</span>
            <h2 className="mt-1 font-display text-2xl font-bold text-white">
              Refrigerator Ingredient Inventory
            </h2>
            <p className="mt-0.5 text-xs text-[#B0B0B0]">
              Only <span className="font-semibold text-emerald-400">confirmed</span>{' '}
              ingredients are treated as reliable inventory for recipe matching.
            </p>
          </div>
          <div className="flex flex-wrap gap-2.5">
            {recognizedPendingIds.length > 0 &&
              recognizedPendingIds.length < ingredients.length && (
                <button
                  type="button"
                  onClick={() => onConfirmAll(recognizedPendingIds)}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-[#1E8E5A]/60 bg-[#1E8E5A]/15 px-3.5 py-2 text-xs font-semibold uppercase tracking-wider text-[#4ADE80] transition hover:bg-[#1E8E5A] hover:text-white"
                >
                  <Check className="h-4 w-4" />
                  Confirm Food ({recognizedPendingIds.length})
                </button>
              )}
            {ingredients.some((i) => !i.is_rejected) && (
              <button
                type="button"
                onClick={() => onConfirmAll(null)}
                className="inline-flex items-center gap-1.5 rounded-xl border border-white/15 bg-[#06110C] px-3.5 py-2 text-xs font-semibold uppercase tracking-wider text-white transition hover:border-[#1E8E5A]"
              >
                <CheckCheck className="h-4 w-4 text-emerald-400" />
                Confirm All ({ingredients.filter((i) => !i.is_rejected).length})
              </button>
            )}
            <Link
              to={`/recipes?scanId=${scanId}`}
              className={`inline-flex items-center gap-1.5 rounded-xl px-4 py-2 text-xs font-semibold uppercase tracking-wider shadow-crimson transition ${
                confirmedCount > 0
                  ? 'bg-[#A31C1B] text-white hover:bg-[#BE2322]'
                  : 'pointer-events-none border border-white/10 bg-[#06110C] text-[#B0B0B0]/50'
              }`}
            >
              <UtensilsCrossed className="h-4 w-4" />
              Find Recipes ({confirmedCount} confirmed)
            </Link>
          </div>
        </div>

        <div className="mt-5 space-y-3">
          {ingredients.length === 0 ? (
            <p className="rounded-xl border border-dashed border-white/15 bg-[#06110C]/60 p-6 text-center text-sm text-[#B0B0B0]">
              No refrigerator ingredients added yet. Draw a box on the image or add an
              item manually below.
            </p>
          ) : (
            ingredients.map((item) => (
              <div
                key={item.id}
                className="flex flex-wrap items-center gap-2.5 rounded-xl border border-white/[0.08] bg-[#06110C] p-3"
              >
                <input
                  type="text"
                  aria-label="Ingredient name"
                  value={getField(item, 'name')}
                  onChange={(e) => setField(item.id, 'name', e.target.value)}
                  onBlur={() => hasUnsavedRowChanges(item) && saveRow(item)}
                  className="min-w-[140px] flex-1 rounded-lg border border-white/15 bg-[#171717] px-3 py-1.5 text-sm font-medium capitalize text-white outline-none focus:border-[#A31C1B]"
                />
                <input
                  type="number"
                  min={0.01}
                  step="any"
                  placeholder="Qty"
                  aria-label="Quantity"
                  value={getField(item, 'quantity')}
                  onChange={(e) => setField(item.id, 'quantity', e.target.value)}
                  onBlur={() => hasUnsavedRowChanges(item) && saveRow(item)}
                  className="w-20 rounded-lg border border-white/15 bg-[#171717] px-2.5 py-1.5 font-mono text-sm text-white outline-none focus:border-[#A31C1B]"
                />
                <input
                  type="text"
                  placeholder="Unit"
                  aria-label="Unit"
                  value={getField(item, 'unit')}
                  onChange={(e) => setField(item.id, 'unit', e.target.value)}
                  onBlur={() => hasUnsavedRowChanges(item) && saveRow(item)}
                  className="w-24 rounded-lg border border-white/15 bg-[#171717] px-2.5 py-1.5 text-sm text-white outline-none focus:border-[#A31C1B]"
                />
                {item.bbox && onLocateIngredient && (
                  <button
                    type="button"
                    aria-label={`Locate ${item.name} on photo`}
                    className="rounded-lg border border-white/15 px-2.5 py-1 text-xs text-white hover:bg-white/10"
                    onClick={() => onLocateIngredient(item.id)}
                  >
                    Locate
                  </button>
                )}
                <span
                  className={`rounded-lg border px-2.5 py-1 text-[11px] font-semibold ${
                    item.is_rejected
                      ? 'border-rose-500/45 bg-rose-500/15 text-rose-300'
                      : item.is_confirmed
                        ? 'border-[#1E8E5A]/45 bg-[#1E8E5A]/15 text-emerald-300'
                        : item.is_uncertain
                          ? 'border-amber-500/45 bg-amber-500/15 text-amber-300'
                          : 'border-white/15 bg-white/5 text-[#B0B0B0]'
                  }`}
                >
                  {item.is_rejected
                    ? 'Rejected'
                    : item.is_confirmed
                      ? 'Confirmed'
                      : item.is_uncertain
                        ? 'Review'
                        : 'Detected'}
                </span>
                <button
                  type="button"
                  onClick={() => saveRow(item, !item.is_confirmed, false)}
                  className={`inline-flex items-center gap-1 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                    item.is_confirmed && !item.is_rejected
                      ? 'bg-[#1E8E5A] text-white hover:bg-[#177248]'
                      : 'border border-[#A31C1B] bg-[#A31C1B]/20 text-[#ff9b9a] hover:bg-[#A31C1B]/35'
                  }`}
                >
                  <Check className="h-3.5 w-3.5" />
                  {item.is_confirmed && !item.is_rejected ? 'Confirmed' : 'Confirm'}
                </button>
                <button
                  type="button"
                  onClick={() => saveRow(item, false, !item.is_rejected)}
                  className={`rounded-lg border px-2.5 py-1.5 text-xs font-semibold transition ${
                    item.is_rejected
                      ? 'border-white/20 bg-white/10 text-white hover:bg-white/20'
                      : 'border-rose-500/35 bg-rose-500/10 text-rose-300 hover:bg-rose-500/20'
                  }`}
                >
                  {item.is_rejected ? 'Restore' : 'Reject'}
                </button>
                <button
                  type="button"
                  onClick={() => onDeleteIngredient(item.id)}
                  title="Remove false detection"
                  className="rounded-lg p-1.5 text-[#B0B0B0] transition hover:bg-[#A31C1B]/20 hover:text-white"
                >
                  <Trash2 className="h-4 w-4" />
                </button>
              </div>
            ))
          )}
        </div>

        <form
          onSubmit={submitManual}
          className="mt-5 flex flex-wrap gap-2.5 border-t border-white/[0.08] pt-4"
        >
          <input
            type="text"
            required
            placeholder="Add missing fridge item (e.g., milk, paneer)"
            value={manualForm.name}
            onChange={(e) => setManualForm((f) => ({ ...f, name: e.target.value }))}
            className="min-w-[200px] flex-1 rounded-xl border border-white/15 bg-[#06110C] px-3.5 py-2 text-sm text-white placeholder-[#B0B0B0]/60 outline-none focus:border-[#A31C1B]"
          />
          <input
            type="number"
            min={0.01}
            step="any"
            placeholder="Qty"
            value={manualForm.quantity}
            onChange={(e) => setManualForm((f) => ({ ...f, quantity: e.target.value }))}
            className="w-20 rounded-xl border border-white/15 bg-[#06110C] px-3 py-2 text-sm text-white placeholder-[#B0B0B0]/60 outline-none focus:border-[#A31C1B]"
          />
          <input
            type="text"
            placeholder="Unit (pcs, g)"
            value={manualForm.unit}
            onChange={(e) => setManualForm((f) => ({ ...f, unit: e.target.value }))}
            className="w-28 rounded-xl border border-white/15 bg-[#06110C] px-3 py-2 text-sm text-white placeholder-[#B0B0B0]/60 outline-none focus:border-[#A31C1B]"
          />
          <button
            type="submit"
            className="inline-flex items-center gap-1.5 rounded-xl bg-[#A31C1B] px-4 py-2 text-xs font-semibold uppercase tracking-wider text-white shadow-crimson transition hover:bg-[#BE2322]"
          >
            <Plus className="h-4 w-4" />
            Add Fridge Item
          </button>
        </form>
      </section>

      <section className="rounded-2xl border border-white/[0.08] bg-[#171717] p-4 shadow-luxury sm:p-6 lg:col-span-4">
        <span className="eyebrow-label">Dry &amp; Spice Shelf</span>
        <h2 className="mt-1 font-display text-2xl font-bold text-white">
          Pantry Staples
        </h2>
        <p className="mt-1 text-xs text-[#B0B0B0]">
          Stored separately from scanned refrigerator items (e.g., salt, olive oil, cumin).
        </p>

        <ul className="mt-4 space-y-2">
          {pantryItems.length === 0 ? (
            <li className="text-xs text-[#B0B0B0]/70">No pantry staples saved yet.</li>
          ) : (
            pantryItems.map((item) => (
              <li
                key={item.id}
                className="flex items-center justify-between gap-2 rounded-xl border border-white/[0.08] bg-[#06110C] px-3.5 py-2.5 text-xs"
              >
                <label className="flex cursor-pointer items-center gap-2.5 font-medium capitalize text-white">
                  <input
                    type="checkbox"
                    checked={item.is_available}
                    onChange={() => onTogglePantryItem(item)}
                    className="h-4 w-4 accent-[#A31C1B]"
                  />
                  <span>
                    {item.name}
                    {item.quantity ? ` (${item.quantity} ${item.unit || ''})` : ''}
                  </span>
                </label>
                <button
                  type="button"
                  onClick={() => onDeletePantryItem(item.id)}
                  className="text-[#B0B0B0] transition hover:text-[#A31C1B]"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </li>
            ))
          )}
        </ul>

        <form
          onSubmit={submitPantry}
          className="mt-4 space-y-2.5 border-t border-white/[0.08] pt-4"
        >
          <input
            type="text"
            required
            placeholder="Add pantry staple (e.g., salt, turmeric)"
            value={pantryForm.name}
            onChange={(e) => setPantryForm((f) => ({ ...f, name: e.target.value }))}
            className="w-full rounded-xl border border-white/15 bg-[#06110C] px-3 py-2 text-xs text-white placeholder-[#B0B0B0]/60 outline-none focus:border-[#A31C1B]"
          />
          <div className="flex gap-2">
            <input
              type="number"
              min={0.01}
              step="any"
              placeholder="Qty"
              value={pantryForm.quantity}
              onChange={(e) => setPantryForm((f) => ({ ...f, quantity: e.target.value }))}
              className="w-20 rounded-xl border border-white/15 bg-[#06110C] px-3 py-2 text-xs text-white placeholder-[#B0B0B0]/60 outline-none focus:border-[#A31C1B]"
            />
            <input
              type="text"
              placeholder="Unit"
              value={pantryForm.unit}
              onChange={(e) => setPantryForm((f) => ({ ...f, unit: e.target.value }))}
              className="min-w-0 flex-1 rounded-xl border border-white/15 bg-[#06110C] px-3 py-2 text-xs text-white placeholder-[#B0B0B0]/60 outline-none focus:border-[#A31C1B]"
            />
            <button
              type="submit"
              className="rounded-xl bg-[#A31C1B] px-3.5 py-2 text-xs font-semibold uppercase tracking-wider text-white transition hover:bg-[#BE2322]"
            >
              Add
            </button>
          </div>
        </form>
      </section>
    </div>
  )
}
