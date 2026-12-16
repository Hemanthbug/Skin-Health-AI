import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { getCases } from '../api/client'
import Navbar from '../components/Navbar'
import { AlertTriangle, ChevronRight } from 'lucide-react'

export default function ClinicianCases() {
  const [items, setItems] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    getCases().then(r => setItems(r.data.items))
      .catch(() => setError('Could not load shared cases.'))
      .finally(() => setLoading(false))
  }, [])

  return <div className="min-h-screen bg-surface"><Navbar />
    <main className="max-w-5xl mx-auto px-4 sm:px-6 py-8">
      <h1 className="text-2xl font-bold text-slate-800">Shared cases</h1>
      <p className="text-sm text-muted mt-1 mb-6">Analyses patients have chosen to share with you. Model results are experimental and need your judgement.</p>
      {error && <p role="alert" className="text-red-700 mb-4">{error}</p>}
      <div className="card">
        {loading ? <p role="status" className="text-sm text-muted">Loading…</p>
          : items.length === 0 ? <p className="text-sm text-muted">No patient has shared an analysis with you yet.</p>
          : <ul className="divide-y divide-border">
            {items.map(c => <li key={c.analysis_id}>
              <Link to={`/clinician/cases/${c.analysis_id}`} className="flex items-center gap-4 py-3 px-2 rounded-lg hover:bg-slate-50">
                <div className="flex-1 min-w-0">
                  <p className="font-medium text-slate-800">{c.patient_name} · #{c.analysis_id}</p>
                  <p className="text-sm text-muted truncate">Model suggestion: {c.predicted_class || '—'}{c.confidence != null && ` (${Math.round(c.confidence * 100)}%)`} · {c.input_type}</p>
                  <p className="text-xs text-muted">Shared {new Date(c.shared_at).toLocaleString()}</p>
                </div>
                {c.melanoma_alert && <span className="inline-flex items-center gap-1 rounded-full bg-red-100 px-2.5 py-1 text-xs font-medium text-red-800"><AlertTriangle className="w-3.5 h-3.5" />Melanoma check</span>}
                <span className={`rounded-full px-2.5 py-1 text-xs font-medium ${c.review_count ? 'bg-emerald-100 text-emerald-800' : 'bg-amber-100 text-amber-800'}`}>
                  {c.review_count ? 'Reviewed' : 'Needs review'}
                </span>
                <ChevronRight className="w-4 h-4 text-muted" />
              </Link>
            </li>)}
          </ul>}
      </div>
    </main>
  </div>
}
