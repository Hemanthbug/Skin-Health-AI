import { Link, useNavigate, useLocation } from 'react-router-dom'
import { useAuth } from '../hooks/useAuth'
import { Activity, Upload, Clock, User, LogOut, Menu, X, Stethoscope, Shield } from 'lucide-react'
import RoleBadge from './RoleBadge'
import { useState } from 'react'

const baseLinks = [
  { to: '/dashboard', label: 'Dashboard', icon: Activity },
  { to: '/upload',    label: 'Analyse',   icon: Upload },
  { to: '/history',   label: 'History',   icon: Clock },
  { to: '/profile',   label: 'Profile',   icon: User },
]
const roleLinks = {
  clinician: [{ to: '/clinician', label: 'Shared cases', icon: Stethoscope }],
  admin:     [{ to: '/admin',     label: 'Admin',        icon: Shield }],
}

export default function Navbar() {
  const { user, signOut } = useAuth()
  const navLinks = [...baseLinks.slice(0, 3), ...(roleLinks[user?.role] || []), baseLinks[3]]
  const navigate = useNavigate()
  const location = useLocation()
  const [open, setOpen] = useState(false)

  const handleSignOut = () => { signOut(); navigate('/') }

  return (
    <nav className="bg-white border-b border-border sticky top-0 z-40 shadow-sm">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex items-center justify-between h-16">
          {/* Logo */}
          <Link to="/dashboard" className="flex items-center gap-2 font-bold text-primary text-lg">
            <div className="w-8 h-8 bg-primary rounded-lg flex items-center justify-center">
              <Activity className="w-5 h-5 text-white" />
            </div>
            SkinHealth AI
          </Link>

          {/* Desktop nav */}
          <div className="hidden md:flex items-center gap-1">
            {navLinks.map(({ to, label, icon: Icon }) => (
              <Link key={to} to={to}
                className={`flex items-center gap-1.5 px-3 py-2 rounded-lg text-sm font-medium transition-colors ${
                  location.pathname === to
                    ? 'bg-blue-50 text-primary'
                    : 'text-slate-600 hover:bg-slate-100'
                }`}>
                <Icon className="w-4 h-4" /> {label}
              </Link>
            ))}
          </div>

          {/* Right */}
          <div className="hidden md:flex items-center gap-3">
            <div className="text-sm text-muted">
              <span className="font-medium text-slate-800">{user?.name}</span>
              <RoleBadge role={user?.role} className="ml-2" />
            </div>
            <button onClick={handleSignOut}
              className="flex items-center gap-1.5 text-sm text-slate-500 hover:text-danger transition-colors px-2 py-1 rounded-lg hover:bg-red-50">
              <LogOut className="w-4 h-4" /> Sign out
            </button>
          </div>

          {/* Mobile toggle */}
          <button className="md:hidden p-2" onClick={() => setOpen(!open)}>
            {open ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
          </button>
        </div>
      </div>

      {/* Mobile menu */}
      {open && (
        <div className="md:hidden bg-white border-t border-border px-4 py-3 space-y-1">
          {navLinks.map(({ to, label, icon: Icon }) => (
            <Link key={to} to={to} onClick={() => setOpen(false)}
              className={`flex items-center gap-2 px-3 py-2.5 rounded-lg text-sm font-medium ${
                location.pathname === to ? 'bg-blue-50 text-primary' : 'text-slate-600 hover:bg-slate-100'
              }`}>
              <Icon className="w-4 h-4" /> {label}
            </Link>
          ))}
          <button onClick={handleSignOut}
            className="flex items-center gap-2 w-full px-3 py-2.5 text-sm text-danger hover:bg-red-50 rounded-lg">
            <LogOut className="w-4 h-4" /> Sign out
          </button>
        </div>
      )}
    </nav>
  )
}
