import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom'
import { AuthProvider, useAuth } from './hooks/useAuth'
import Landing   from './pages/Landing'
import Login     from './pages/Login'
import Signup    from './pages/Signup'
import Dashboard from './pages/Dashboard'
import Upload    from './pages/Upload'
import Result    from './pages/Result'
import History   from './pages/History'
import Profile   from './pages/Profile'
import ClinicianCases from './pages/ClinicianCases'
import Admin     from './pages/Admin'

function ProtectedRoute({ children }) {
  const { user, loading } = useAuth()
  if (loading) return (
    <div className="min-h-screen flex items-center justify-center">
      <div className="text-center">
        <div className="spinner w-8 h-8 border-3 border-primary mx-auto mb-3" />
        <p className="text-muted text-sm">Loading…</p>
      </div>
    </div>
  )
  return user ? children : <Navigate to="/login" replace />
}

// Page-level role check for the menu and routing. The backend enforces every
// role rule itself; this only keeps people off pages they can't use.
function RoleRoute({ roles, children }) {
  const { user } = useAuth()
  return (
    <ProtectedRoute>
      {roles.includes(user?.role) ? children : <Navigate to="/dashboard" replace />}
    </ProtectedRoute>
  )
}

function PublicRoute({ children }) {
  const { user, loading } = useAuth()
  if (loading) return null
  return user ? <Navigate to="/dashboard" replace /> : children
}

export default function App() {
  return (
    <AuthProvider>
      <BrowserRouter>
        <Routes>
          <Route path="/"          element={<Landing />} />
          <Route path="/login"     element={<PublicRoute><Login /></PublicRoute>} />
          <Route path="/signup"    element={<PublicRoute><Signup /></PublicRoute>} />
          <Route path="/dashboard" element={<ProtectedRoute><Dashboard /></ProtectedRoute>} />
          <Route path="/upload"    element={<ProtectedRoute><Upload /></ProtectedRoute>} />
          <Route path="/result/:id" element={<ProtectedRoute><Result /></ProtectedRoute>} />
          <Route path="/history"   element={<ProtectedRoute><History /></ProtectedRoute>} />
          <Route path="/profile"   element={<ProtectedRoute><Profile /></ProtectedRoute>} />
          <Route path="/clinician" element={<RoleRoute roles={['clinician']}><ClinicianCases /></RoleRoute>} />
          <Route path="/clinician/cases/:id" element={<RoleRoute roles={['clinician']}><Result clinician /></RoleRoute>} />
          <Route path="/admin"     element={<RoleRoute roles={['admin']}><Admin /></RoleRoute>} />
          <Route path="*"          element={<Navigate to="/" replace />} />
        </Routes>
      </BrowserRouter>
    </AuthProvider>
  )
}
