import { useState } from 'react'
import { useAuth } from '../hooks/useAuth'
import { requestClinicianAccess } from '../api/client'
import RoleBadge from '../components/RoleBadge'
import Navbar from '../components/Navbar'
import { useNavigate } from 'react-router-dom'
import { User, Mail, Calendar, LogOut, ShieldCheck, Stethoscope } from 'lucide-react'

export default function Profile() {
  const { user, signOut, signIn } = useAuth()
  const navigate = useNavigate()
  const [requestError, setRequestError] = useState('')
  const [requesting, setRequesting] = useState(false)

  async function askForClinicianAccess() {
    setRequesting(true); setRequestError('')
    try {
      const { data } = await requestClinicianAccess()
      signIn(localStorage.getItem('token'), data)
    } catch { setRequestError('Could not send the request. Please try again.') }
    finally { setRequesting(false) }
  }

  const handleSignOut = () => { signOut(); navigate('/') }

  return (
    <div className="min-h-screen bg-surface">
      <Navbar />
      <main className="max-w-2xl mx-auto px-4 sm:px-6 py-10">
        <h1 className="text-2xl font-bold text-slate-800 mb-6">Profile & Settings</h1>

        {/* Profile card */}
        <div className="card mb-6">
          <div className="flex items-center gap-4 mb-6">
            <div className="w-14 h-14 bg-primary/10 rounded-full flex items-center justify-center">
              <User className="w-7 h-7 text-primary" />
            </div>
            <div>
              <h2 className="text-lg font-semibold text-slate-800">{user?.name} <RoleBadge role={user?.role} className="ml-1 align-middle" /></h2>
              <p className="text-sm text-muted">{user?.email}</p>
            </div>
          </div>

          <div className="space-y-3">
            <div className="flex items-center gap-3 p-3 bg-slate-50 rounded-lg">
              <Mail className="w-4 h-4 text-muted flex-shrink-0" />
              <div>
                <p className="text-xs text-muted">Email</p>
                <p className="text-sm font-medium text-slate-800">{user?.email}</p>
              </div>
            </div>
            <div className="flex items-center gap-3 p-3 bg-slate-50 rounded-lg">
              <Calendar className="w-4 h-4 text-muted flex-shrink-0" />
              <div>
                <p className="text-xs text-muted">Member since</p>
                <p className="text-sm font-medium text-slate-800">
                  {user?.created_at
                    ? new Date(user.created_at).toLocaleDateString('en-US', { month: 'long', year: 'numeric' })
                    : '—'}
                </p>
              </div>
            </div>
          </div>
        </div>

        {/* Clinician access */}
        {user?.role === 'patient' && <div className="card mb-6">
          <div className="flex items-start gap-3">
            <Stethoscope className="w-5 h-5 text-emerald-700 flex-shrink-0 mt-0.5" />
            <div className="flex-1">
              <h3 className="text-sm font-semibold text-slate-800 mb-1">Clinician access</h3>
              {user.clinician_status === 'pending'
                ? <p className="text-sm text-muted">Your request is waiting for an admin to approve it.</p>
                : <>
                  <p className="text-sm text-muted mb-3">Healthcare professionals can ask an admin for clinician access, to review analyses that patients share with them.
                    {user.clinician_status === 'rejected' && ' Your previous request was not approved.'}</p>
                  <button onClick={askForClinicianAccess} disabled={requesting} className="btn-outline text-sm disabled:opacity-50">Request clinician access</button>
                </>}
              {requestError && <p role="alert" className="text-sm text-red-700 mt-2">{requestError}</p>}
            </div>
          </div>
        </div>}

        {/* Disclaimer */}
        <div className="card mb-6 border-amber-200">
          <div className="flex items-start gap-3">
            <ShieldCheck className="w-5 h-5 text-amber-500 flex-shrink-0 mt-0.5" />
            <div>
              <h3 className="text-sm font-semibold text-slate-800 mb-1">Medical Disclaimer</h3>
              <p className="text-xs text-slate-600 leading-relaxed">
                SkinHealth AI is an educational and research tool powered by artificial intelligence.
                All analysis results are for informational purposes only and do not constitute
                medical advice, diagnosis, or treatment. Always consult a qualified dermatologist
                or healthcare professional for medical concerns.
              </p>
            </div>
          </div>
        </div>

        {/* Sign out */}
        <button onClick={handleSignOut}
          className="flex items-center gap-2 text-danger border border-red-200 px-4 py-2.5 rounded-lg hover:bg-red-50 transition-colors text-sm font-medium w-full justify-center">
          <LogOut className="w-4 h-4" /> Sign out
        </button>
      </main>
    </div>
  )
}
