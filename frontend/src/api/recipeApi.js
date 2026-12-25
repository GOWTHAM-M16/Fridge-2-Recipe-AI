import { apiClient } from './client'

export async function fetchRecipes(params = {}) {
  const response = await apiClient.get('/recipes', { params })
  return response.data
}

export async function matchRecipes(payload) {
  const response = await apiClient.post('/recipes/match', payload)
  return response.data
}

export async function fetchRecipeDetail(recipeId) {
  const response = await apiClient.get(`/recipes/${recipeId}`)
  return response.data
}

export async function fetchSingleRecipeMatch(recipeId, scanId = null, includePantry = true) {
  const params = { include_pantry: includePantry }
  if (scanId) params.scan_id = scanId
  const response = await apiClient.get(`/recipes/${recipeId}/match`, { params })
  return response.data
}

export async function semanticSearchRecipes(params = {}) {
  const response = await apiClient.get('/recipes/search', { params })
  return response.data
}

export async function fetchSimilarRecipes(recipeId, topK = 6) {
  const response = await apiClient.get(`/recipes/${recipeId}/similar`, {
    params: { top_k: topK },
  })
  return response.data
}

export async function requestRecipeAssist(recipeId, payload) {
  const response = await apiClient.post(`/recipes/${recipeId}/assist`, payload, {
    timeout: 90000,
  })
  return response.data
}

export async function fetchPersonalizedRecommendations(payload) {
  const response = await apiClient.post('/recommendations', payload)
  return response.data
}

export async function rateRecipe(recipeId, payload) {
  const response = await apiClient.post(`/recipes/${recipeId}/rate`, payload)
  return response.data
}

export async function recordRecipeView(recipeId) {
  const response = await apiClient.post(`/recipes/${recipeId}/view`)
  return response.data
}

export async function fetchDetailedRatings() {
  const response = await apiClient.get('/ratings/me')
  return response.data
}
