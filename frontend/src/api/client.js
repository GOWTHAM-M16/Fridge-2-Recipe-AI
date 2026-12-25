import axios from 'axios'

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000/api/v1'

const TOKEN_STORAGE_KEY = 'f2r_auth_tokens'

export function getStoredTokens() {
  try {
    const raw = localStorage.getItem(TOKEN_STORAGE_KEY)
    return raw ? JSON.parse(raw) : null
  } catch {
    return null
  }
}

export function setStoredTokens(tokens) {
  if (!tokens) {
    localStorage.removeItem(TOKEN_STORAGE_KEY)
    return
  }
  localStorage.setItem(TOKEN_STORAGE_KEY, JSON.stringify(tokens))
}

export function extractApiError(error, fallbackMessage = 'Request failed.') {
  const data = error?.response?.data
  if (data?.error?.message) {
    const firstDetail = data?.error?.details?.errors?.[0]?.msg
    return firstDetail ? `${data.error.message} (${firstDetail})` : data.error.message
  }
  if (typeof data?.detail === 'string') {
    return data.detail
  }
  return error?.message || fallbackMessage
}

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 30000,
  headers: {
    'Content-Type': 'application/json',
  },
})

apiClient.interceptors.request.use((config) => {
  const tokens = getStoredTokens()
  if (tokens?.access_token && !config.headers.Authorization) {
    config.headers.Authorization = `Bearer ${tokens.access_token}`
  }
  return config
})

let refreshPromise = null

apiClient.interceptors.response.use(
  (response) => response,
  async (error) => {
    const originalRequest = error?.config
    const status = error?.response?.status
    const requestUrl = originalRequest?.url || ''

    const isAuthRoute =
      requestUrl.includes('/auth/login') ||
      requestUrl.includes('/auth/register') ||
      requestUrl.includes('/auth/refresh')

    if (status === 401 && originalRequest && !originalRequest._retry && !isAuthRoute) {
      const tokens = getStoredTokens()
      if (!tokens?.refresh_token) {
        setStoredTokens(null)
        return Promise.reject(error)
      }

      originalRequest._retry = true
      try {
        if (!refreshPromise) {
          refreshPromise = axios
            .post(`${API_BASE_URL}/auth/refresh`, {
              refresh_token: tokens.refresh_token,
            })
            .then((res) => {
              setStoredTokens(res.data)
              return res.data
            })
            .finally(() => {
              refreshPromise = null
            })
        }

        const freshTokens = await refreshPromise
        originalRequest.headers.Authorization = `Bearer ${freshTokens.access_token}`
        return apiClient(originalRequest)
      } catch (refreshError) {
        setStoredTokens(null)
        window.dispatchEvent(new CustomEvent('f2r:auth-expired'))
        return Promise.reject(refreshError)
      }
    }

    return Promise.reject(error)
  }
)

export async function fetchHealthStatus() {
  const response = await apiClient.get('/health')
  return response.data
}

export async function fetchModelReadiness() {
  const response = await apiClient.get('/health/models')
  return response.data
}
