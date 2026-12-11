import { useAuth } from '../hooks/useAuth'
import Navbar from '../components/Navbar'
import { useNavigate } from 'react-router-dom'
import { User, Mail, Calendar, LogOut, ShieldCheck } from 'lucide-react'

export default function Profile() {
  const { user, signOut } = useAuth()
  const navigate = useNavigate()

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
              <h2 className="text-lg font-semibold text-slate-800">{user?.name}</h2>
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
