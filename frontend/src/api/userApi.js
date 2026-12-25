import { apiClient } from './client'

export async function fetchMyProfile() {
  const response = await apiClient.get('/users/me')
  return response.data
}

export async function updateMyProfile(payload) {
  const response = await apiClient.patch('/users/me', payload)
  return response.data
}

export async function changeMyPassword(payload) {
  const response = await apiClient.post('/users/me/password', payload)
  return response.data
}

export async function fetchDashboardSummary() {
  const response = await apiClient.get('/users/me/dashboard')
  return response.data
}

export async function fetchMyScans({ offset = 0, limit = 20 } = {}) {
  const response = await apiClient.get('/users/me/scans', {
    params: { offset, limit },
  })
  return response.data
}

export async function fetchMyRatings({ offset = 0, limit = 20 } = {}) {
  const response = await apiClient.get('/users/me/ratings', {
    params: { offset, limit },
  })
  return response.data
}
