import { apiClient } from './client'

export async function registerUser(payload) {
  const response = await apiClient.post('/auth/register', payload)
  return response.data
}

export async function loginUser(payload) {
  const response = await apiClient.post('/auth/login', payload)
  return response.data
}

export async function logoutUser(refreshToken) {
  const response = await apiClient.post('/auth/logout', {
    refresh_token: refreshToken || null,
  })
  return response.data
}
