import { useState } from 'react'
import { Check, Lock, Save } from 'lucide-react'
import { extractApiError } from '../api/client'
import { changeMyPassword, updateMyProfile } from '../api/userApi'
import AppLayout from '../components/AppLayout'
import ErrorBanner from '../components/ErrorBanner'
import { useAuth } from '../hooks/useAuth'

const DIETARY_OPTIONS = [
  'vegetarian',
  'vegan',
  'gluten-free',
  'dairy-free',
  'high-protein',
  'low-sugar',
]

export default function ProfilePage() {
  const { user, setUser } = useAuth()
  const [fullName, setFullName] = useState(user?.full_name || '')
  const [dietary, setDietary] = useState(user?.dietary_preferences || [])
  const [categoriesText, setCategoriesText] = useState(
    (user?.preferred_categories || []).join(', ')
  )
  const [prepTime, setPrepTime] = useState(user?.preferred_prep_time_minutes ?? '')
  const [profileStatus, setProfileStatus] = useState({ type: '', text: '' })
  const [savingProfile, setSavingProfile] = useState(false)

  const [passwords, setPasswords] = useState({
    current_password: '',
    new_password: '',
    confirm_password: '',
  })
  const [passwordStatus, setPasswordStatus] = useState({ type: '', text: '' })
  const [savingPassword, setSavingPassword] = useState(false)

  function toggleDietary(tag) {
    setDietary((prev) =>
      prev.includes(tag) ? prev.filter((item) => item !== tag) : [...prev, tag]
    )
  }

  async function handleSaveProfile(e) {
    e.preventDefault()
    setProfileStatus({ type: '', text: '' })
    setSavingProfile(true)
    try {
      const categories = categoriesText
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean)

      const updated = await updateMyProfile({
        full_name: fullName.trim() || null,
        dietary_preferences: dietary,
        preferred_categories: categories,
        preferred_prep_time_minutes: prepTime === '' ? null : Number(prepTime),
      })
      setUser(updated)
      setProfileStatus({ type: 'success', text: 'Profile and preferences saved.' })
    } catch (err) {
      setProfileStatus({
        type: 'error',
        text: extractApiError(err, 'Could not update profile.'),
      })
    } finally {
      setSavingProfile(false)
    }
  }

  async function handleChangePassword(e) {
    e.preventDefault()
    setPasswordStatus({ type: '', text: '' })

    if (passwords.new_password !== passwords.confirm_password) {
      setPasswordStatus({ type: 'error', text: 'New passwords do not match.' })
      return
    }

    setSavingPassword(true)
    try {
      await changeMyPassword({
        current_password: passwords.current_password,
        new_password: passwords.new_password,
      })
      setPasswords({ current_password: '', new_password: '', confirm_password: '' })
      setPasswordStatus({ type: 'success', text: 'Password updated securely.' })
    } catch (err) {
      setPasswordStatus({
        type: 'error',
        text: extractApiError(err, 'Could not update password.'),
      })
    } finally {
      setSavingPassword(false)
    }
  }

  return (
    <AppLayout
      title="Profile & Dietary Preferences"
      subtitle="Manage your saved dietary filters, cooking preferences, and account security."
    >
      <div className="grid gap-8 lg:grid-cols-12">
        <form
          onSubmit={handleSaveProfile}
          className="rounded-2xl border border-white/10 bg-[#171717] p-6 shadow-luxury lg:col-span-7"
        >
          <p className="eyebrow-label text-[#B0B0B0]">Account Preferences</p>
          <h2 className="mt-1 font-display text-2xl font-semibold text-white">
            Cooking Profile
          </h2>
          <p className="mt-1 text-xs text-[#B0B0B0]">
            Signed in as <span className="font-semibold text-white">{user?.email}</span> (@
            {user?.username})
          </p>

          {profileStatus.type === 'error' && (
            <div className="mt-4">
              <ErrorBanner message={profileStatus.text} />
            </div>
          )}
          {profileStatus.type === 'success' && (
            <div className="mt-4 rounded-xl border border-[#1E8E5A]/45 bg-[#1E8E5A]/15 px-4 py-2.5 text-sm text-[#4ADE80]">
              {profileStatus.text}
            </div>
          )}

          <div className="mt-6 space-y-5">
            <div>
              <label
                htmlFor="fullName"
                className="block text-[11px] font-semibold uppercase tracking-[0.14em] text-[#B0B0B0]"
              >
                Full name
              </label>
              <input
                id="fullName"
                type="text"
                value={fullName}
                onChange={(e) => setFullName(e.target.value)}
                className="mt-2 w-full rounded-xl border border-white/15 bg-[#06110C] px-3.5 py-2.5 text-sm text-white placeholder:text-white/30 outline-none transition focus:border-[#A31C1B] focus:ring-2 focus:ring-[#A31C1B]/30"
              />
            </div>

            <div>
              <span className="block text-[11px] font-semibold uppercase tracking-[0.14em] text-[#B0B0B0]">
                Saved Dietary Preferences
              </span>
              <div className="mt-2.5 flex flex-wrap gap-2">
                {DIETARY_OPTIONS.map((tag) => {
                  const active = dietary.includes(tag)
                  return (
                    <button
                      key={tag}
                      type="button"
                      onClick={() => toggleDietary(tag)}
                      className={`inline-flex items-center gap-1.5 rounded-full border px-3.5 py-1.5 text-xs font-semibold capitalize transition ${
                        active
                          ? 'border-[#A31C1B] bg-[#A31C1B] text-white shadow-crimson'
                          : 'border-white/15 bg-[#06110C] text-[#B0B0B0] hover:border-white/35 hover:text-white'
                      }`}
                    >
                      {active && <Check className="h-3.5 w-3.5" />}
                      {tag}
                    </button>
                  )
                })}
              </div>
            </div>

            <div className="grid gap-4 sm:grid-cols-2">
              <div>
                <label
                  htmlFor="categories"
                  className="block text-[11px] font-semibold uppercase tracking-[0.14em] text-[#B0B0B0]"
                >
                  Preferred Categories (comma-separated)
                </label>
                <input
                  id="categories"
                  type="text"
                  value={categoriesText}
                  onChange={(e) => setCategoriesText(e.target.value)}
                  placeholder="Breakfast, Curry, Salad"
                  className="mt-2 w-full rounded-xl border border-white/15 bg-[#06110C] px-3.5 py-2.5 text-sm text-white placeholder:text-white/30 outline-none transition focus:border-[#A31C1B] focus:ring-2 focus:ring-[#A31C1B]/30"
                />
              </div>

              <div>
                <label
                  htmlFor="prepTime"
                  className="block text-[11px] font-semibold uppercase tracking-[0.14em] text-[#B0B0B0]"
                >
                  Max Preferred Prep Time (minutes)
                </label>
                <input
                  id="prepTime"
                  type="number"
                  min={0}
                  max={600}
                  value={prepTime}
                  onChange={(e) => setPrepTime(e.target.value)}
                  placeholder="30"
                  className="mt-2 w-full rounded-xl border border-white/15 bg-[#06110C] px-3.5 py-2.5 text-sm text-white placeholder:text-white/30 outline-none transition focus:border-[#A31C1B] focus:ring-2 focus:ring-[#A31C1B]/30"
                />
              </div>
            </div>

            <button
              type="submit"
              disabled={savingProfile}
              className="inline-flex items-center gap-2 rounded-full bg-[#A31C1B] px-6 py-2.5 text-xs font-semibold uppercase tracking-[0.14em] text-white shadow-crimson transition hover:bg-[#BE2322] disabled:opacity-50"
            >
              <Save className="h-3.5 w-3.5" />
              {savingProfile ? 'Saving...' : 'Save Preferences'}
            </button>
          </div>
        </form>

        <form
          onSubmit={handleChangePassword}
          className="rounded-2xl border border-white/10 bg-[#171717] p-6 shadow-luxury lg:col-span-5"
        >
          <p className="eyebrow-label text-[#B0B0B0]">Account Security</p>
          <div className="mt-1 flex items-center gap-2">
            <Lock className="h-4 w-4 text-[#A31C1B]" />
            <h2 className="font-display text-2xl font-semibold text-white">
              Change Password
            </h2>
          </div>

          {passwordStatus.type === 'error' && (
            <div className="mt-4">
              <ErrorBanner message={passwordStatus.text} />
            </div>
          )}
          {passwordStatus.type === 'success' && (
            <div className="mt-4 rounded-xl border border-[#1E8E5A]/45 bg-[#1E8E5A]/15 px-4 py-2.5 text-sm text-[#4ADE80]">
              {passwordStatus.text}
            </div>
          )}

          <div className="mt-6 space-y-4">
            <div>
              <label
                htmlFor="current_password"
                className="block text-[11px] font-semibold uppercase tracking-[0.14em] text-[#B0B0B0]"
              >
                Current password
              </label>
              <input
                id="current_password"
                type="password"
                required
                value={passwords.current_password}
                onChange={(e) =>
                  setPasswords((p) => ({ ...p, current_password: e.target.value }))
                }
                className="mt-2 w-full rounded-xl border border-white/15 bg-[#06110C] px-3.5 py-2.5 text-sm text-white placeholder:text-white/30 outline-none transition focus:border-[#A31C1B] focus:ring-2 focus:ring-[#A31C1B]/30"
              />
            </div>

            <div>
              <label
                htmlFor="new_password"
                className="block text-[11px] font-semibold uppercase tracking-[0.14em] text-[#B0B0B0]"
              >
                New password
              </label>
              <input
                id="new_password"
                type="password"
                required
                minLength={8}
                value={passwords.new_password}
                onChange={(e) =>
                  setPasswords((p) => ({ ...p, new_password: e.target.value }))
                }
                className="mt-2 w-full rounded-xl border border-white/15 bg-[#06110C] px-3.5 py-2.5 text-sm text-white placeholder:text-white/30 outline-none transition focus:border-[#A31C1B] focus:ring-2 focus:ring-[#A31C1B]/30"
              />
            </div>

            <div>
              <label
                htmlFor="confirm_password"
                className="block text-[11px] font-semibold uppercase tracking-[0.14em] text-[#B0B0B0]"
              >
                Confirm new password
              </label>
              <input
                id="confirm_password"
                type="password"
                required
                value={passwords.confirm_password}
                onChange={(e) =>
                  setPasswords((p) => ({ ...p, confirm_password: e.target.value }))
                }
                className="mt-2 w-full rounded-xl border border-white/15 bg-[#06110C] px-3.5 py-2.5 text-sm text-white placeholder:text-white/30 outline-none transition focus:border-[#A31C1B] focus:ring-2 focus:ring-[#A31C1B]/30"
              />
            </div>

            <button
              type="submit"
              disabled={savingPassword}
              className="mt-2 w-full rounded-full border border-white/20 bg-[#06110C] py-2.5 text-xs font-semibold uppercase tracking-[0.14em] text-white transition hover:border-[#A31C1B] hover:bg-[#A31C1B] disabled:opacity-50"
            >
              {savingPassword ? 'Updating...' : 'Update Password'}
            </button>
          </div>
        </form>
      </div>
    </AppLayout>
  )
}
