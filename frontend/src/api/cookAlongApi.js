import { apiClient } from './client'

export async function startCookAlong(recipeId) {
  const response = await apiClient.post(`/cook-along/${recipeId}/start`)
  return response.data
}

export async function updateCookAlongProgress(recipeId, payload) {
  const response = await apiClient.patch(`/cook-along/${recipeId}/progress`, payload)
  return response.data
}

export async function completeCookAlong(recipeId, payload = {}) {
  const response = await apiClient.post(`/cook-along/${recipeId}/complete`, payload)
  return response.data
}

export async function fetchCookingHistory() {
  const response = await apiClient.get('/cook-along/history')
  return response.data
}
