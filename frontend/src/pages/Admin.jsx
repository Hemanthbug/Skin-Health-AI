import { useEffect, useState } from 'react'
import { decideClinician, getUsers, setUserRole } from '../api/client'
import { useAuth } from '../hooks/useAuth'
import Navbar from '../components/Navbar'
import RoleBadge from '../components/RoleBadge'

export default function Admin() {
  const { user: me } = useAuth()
  const [users, setUsers] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [busyId, setBusyId] = useState(null)

  const load = () => getUsers().then(r => setUsers(r.data))
    .catch(() => setError('Could not load accounts.')).finally(() => setLoading(false))
  useEffect(() => { load() }, [])

  async function run(id, action) {
    setBusyId(id); setError('')
    try {
      const { data } = await action()
      setUsers(list => list.map(u => u.id === id ? data : u))
    } catch (e) { setError(e.response?.data?.error || 'That change did not work.') }
    finally { setBusyId(null) }
  }

  const pending = users.filter(u => u.clinician_status === 'pending')

  return <div className="min-h-screen bg-surface"><Navbar />
    <main className="max-w-6xl mx-auto px-4 sm:px-6 py-8">
      <h1 className="text-2xl font-bold text-slate-800">Admin</h1>
      <p className="text-sm text-muted mt-1 mb-6">Approve clinicians and manage roles. Admins cannot open patients' photos or results.</p>
      {error && <p role="alert" className="text-red-700 mb-4">{error}</p>}

      <section className="card mb-6" aria-labelledby="pending-title">
        <h2 id="pending-title" className="section-title">Clinician requests ({pending.length})</h2>
        {pending.length === 0 ? <p className="text-sm text-muted">No pending requests.</p>
          : <ul className="divide-y divide-border">
            {pending.map(u => <li key={u.id} className="flex flex-wrap items-center gap-3 py-3">
              <div className="flex-1 min-w-48"><p className="font-medium">{u.name}</p><p className="text-sm text-muted">{u.email}</p></div>
              <button disabled={busyId === u.id} onClick={() => run(u.id, () => decideClinician(u.id, true))} className="btn-primary text-sm disabled:opacity-50">Approve</button>
              <button disabled={busyId === u.id} onClick={() => run(u.id, () => decideClinician(u.id, false))} className="btn-outline text-sm disabled:opacity-50">Reject</button>
            </li>)}
          </ul>}
        <p className="text-xs text-muted mt-3">Check the person's professional licence before approving. Approved clinicians can only see analyses that patients share with them.</p>
      </section>

      <section className="card" aria-labelledby="users-title">
        <h2 id="users-title" className="section-title">All accounts ({users.length})</h2>
        {loading ? <p role="status" className="text-sm text-muted">Loading…</p> : <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead><tr className="text-left text-muted border-b border-border">
              <th className="py-2 pr-3 font-medium">Name</th><th className="py-2 pr-3 font-medium">Email</th>
              <th className="py-2 pr-3 font-medium">Role</th><th className="py-2 pr-3 font-medium">Joined</th><th className="py-2 font-medium">Change role</th>
            </tr></thead>
            <tbody>{users.map(u => <tr key={u.id} className="border-b border-border last:border-0">
              <td className="py-2 pr-3">{u.name}</td>
              <td className="py-2 pr-3 text-muted">{u.email}</td>
              <td className="py-2 pr-3"><RoleBadge role={u.role} />{u.clinician_status === 'pending' && <span className="ml-2 text-xs text-amber-700">requested clinician</span>}</td>
              <td className="py-2 pr-3 text-muted">{new Date(u.created_at).toLocaleDateString()}</td>
              <td className="py-2">{u.id === me?.id ? <span className="text-xs text-muted">This is you</span>
                : <select aria-label={`Role for ${u.name}`} value={u.role} disabled={busyId === u.id}
                    onChange={e => run(u.id, () => setUserRole(u.id, e.target.value))}
                    className="rounded-lg border border-slate-300 px-2 py-1">
                  <option value="patient">Patient</option><option value="clinician">Clinician</option><option value="admin">Admin</option>
                </select>}</td>
            </tr>)}</tbody>
          </table>
        </div>}
      </section>
    </main>
  </div>
}
