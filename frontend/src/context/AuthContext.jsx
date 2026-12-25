import { createContext, useCallback, useEffect, useMemo, useState } from 'react'
import { loginUser, logoutUser, registerUser } from '../api/authApi'
import { getStoredTokens, setStoredTokens } from '../api/client'
import { fetchMyProfile } from '../api/userApi'

export const AuthContext = createContext(null)

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null)
  const [loading, setLoading] = useState(true)

  const clearSession = useCallback(() => {
    setStoredTokens(null)
    setUser(null)
  }, [])

  const hydrateUser = useCallback(async () => {
    const tokens = getStoredTokens()
    if (!tokens?.access_token) {
      setLoading(false)
      return
    }
    try {
      const profile = await fetchMyProfile()
      setUser(profile)
    } catch {
      clearSession()
    } finally {
      setLoading(false)
    }
  }, [clearSession])

  useEffect(() => {
    hydrateUser()
    const onExpired = () => clearSession()
    window.addEventListener('f2r:auth-expired', onExpired)
    return () => window.removeEventListener('f2r:auth-expired', onExpired)
  }, [hydrateUser, clearSession])

  const login = useCallback(async (credentials) => {
    const session = await loginUser(credentials)
    setStoredTokens(session.tokens)
    setUser(session.user)
    return session.user
  }, [])

  const register = useCallback(async (payload) => {
    const session = await registerUser(payload)
    setStoredTokens(session.tokens)
    setUser(session.user)
    return session.user
  }, [])

  const logout = useCallback(async () => {
    const tokens = getStoredTokens()
    try {
      if (tokens?.access_token) {
        await logoutUser(tokens.refresh_token)
      }
    } catch {
      // Clear local credentials even if token already expired server-side.
    } finally {
      clearSession()
    }
  }, [clearSession])

  const value = useMemo(
    () => ({
      user,
      setUser,
      loading,
      isAuthenticated: Boolean(user),
      login,
      register,
      logout,
      refreshProfile: hydrateUser,
    }),
    [user, loading, login, register, logout, hydrateUser]
  )

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>
}
