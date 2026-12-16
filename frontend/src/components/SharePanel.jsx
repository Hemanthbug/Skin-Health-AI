import { useEffect, useState } from 'react'
import { getAvailableClinicians, getSharing, shareWithClinician, stopSharing } from '../api/client'
import { Share2, Stethoscope, X } from 'lucide-react'

/** Patient view: give an approved clinician access to this analysis and read their notes. */
export default function SharePanel({ analysisId }) {
  const [clinicians, setClinicians] = useState([])
  const [sharing, setSharing] = useState({ shares: [], reviews: [] })
  const [choice, setChoice] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    let active = true
    Promise.all([getAvailableClinicians(), getSharing(analysisId)])
      .then(([c, s]) => { if (active) { setClinicians(c.data); setSharing(s.data) } })
      .catch(() => active && setError('Could not load sharing settings.'))
    return () => { active = false }
  }, [analysisId])

  async function run(action) {
    setBusy(true); setError('')
    try { setSharing((await action()).data); setChoice('') }
    catch { setError('That did not work. Please try again.') }
    finally { setBusy(false) }
  }

  const sharedIds = sharing.shares.map(s => s.clinician_id)
  const options = clinicians.filter(c => !sharedIds.includes(c.id))

  return <section className="card mb-6 print:hidden" aria-labelledby="share-title">
    <h3 id="share-title" className="section-title flex items-center gap-2"><Share2 className="w-4 h-4" />Share with a clinician</h3>
    <p className="text-sm text-muted mb-4">Only the clinicians you choose can see this analysis. You can remove access at any time.</p>
    {error && <p role="alert" className="text-sm text-red-700 mb-3">{error}</p>}

    {sharing.shares.length > 0 && <ul className="mb-4 space-y-2">
      {sharing.shares.map(s => <li key={s.clinician_id} className="flex items-center justify-between rounded-lg bg-slate-50 px-3 py-2 text-sm">
        <span className="flex items-center gap-2"><Stethoscope className="w-4 h-4 text-emerald-700" />{s.clinician_name}</span>
        <button disabled={busy} onClick={() => run(() => stopSharing(analysisId, s.clinician_id))}
          className="inline-flex items-center gap-1 text-xs text-slate-500 hover:text-red-700"><X className="w-3.5 h-3.5" />Remove access</button>
      </li>)}
    </ul>}

    {clinicians.length === 0
      ? <p className="text-sm text-muted">No approved clinicians are available yet.</p>
      : options.length > 0 && <div className="flex flex-wrap gap-2">
        <select aria-label="Choose a clinician" value={choice} onChange={e => setChoice(e.target.value)}
          className="flex-1 min-w-48 rounded-xl border border-slate-300 px-3 py-2 text-sm">
          <option value="">Choose a clinician…</option>
          {options.map(c => <option key={c.id} value={c.id}>{c.name}</option>)}
        </select>
        <button disabled={!choice || busy} onClick={() => run(() => shareWithClinician(analysisId, Number(choice)))}
          className="btn-primary disabled:opacity-50">Share</button>
      </div>}

    {sharing.reviews.length > 0 && <div className="mt-5 border-t border-border pt-4">
      <h4 className="text-sm font-semibold mb-2">Clinician notes</h4>
      <ReviewList reviews={sharing.reviews} />
    </div>}
  </section>
}

export function ReviewList({ reviews }) {
  return <ul className="space-y-3">
    {reviews.map(r => <li key={r.id} className="rounded-lg border border-emerald-200 bg-emerald-50 p-3">
      <p className="text-xs text-emerald-900 font-medium mb-1">{r.clinician_name} · {new Date(r.created_at).toLocaleString()}</p>
      <p className="text-sm text-slate-800 whitespace-pre-wrap">{r.note}</p>
    </li>)}
  </ul>
}
