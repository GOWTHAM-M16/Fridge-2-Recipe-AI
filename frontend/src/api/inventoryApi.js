import { apiClient } from './client'

export async function fetchScanInventory(scanId, includePantry = true) {
  const response = await apiClient.get(`/scans/${scanId}/inventory`, {
    params: { include_pantry: includePantry },
  })
  return response.data
}

export async function confirmScanIngredients(scanId, ingredientIds = null) {
  const response = await apiClient.post(`/scans/${scanId}/confirm`, {
    ingredient_ids: ingredientIds,
  })
  return response.data
}

export async function fetchPantryItems() {
  const response = await apiClient.get('/pantry')
  return response.data
}

export async function addPantryItem(payload) {
  const response = await apiClient.post('/pantry', payload)
  return response.data
}

export async function updatePantryItem(itemId, payload) {
  const response = await apiClient.patch(`/pantry/${itemId}`, payload)
  return response.data
}

export async function deletePantryItem(itemId) {
  const response = await apiClient.delete(`/pantry/${itemId}`)
  return response.data
}
