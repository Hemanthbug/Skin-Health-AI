import { useEffect, useState } from 'react'
import { addCaseReview, getCaseReviews } from '../api/client'
import { ReviewList } from './SharePanel'
import { Stethoscope } from 'lucide-react'

/** Clinician view: notes on a shared case. The patient sees these notes. */
export default function ReviewPanel({ analysisId }) {
  const [reviews, setReviews] = useState([])
  const [note, setNote] = useState('')
  const [busy, setBusy] = useState(false)
  const [status, setStatus] = useState('')

  useEffect(() => {
    getCaseReviews(analysisId).then(r => setReviews(r.data)).catch(() => setStatus('Could not load notes.'))
  }, [analysisId])

  async function save(e) {
    e.preventDefault()
    setBusy(true); setStatus('')
    try { setReviews((await addCaseReview(analysisId, note)).data); setNote(''); setStatus('Note saved. The patient can now see it.') }
    catch { setStatus('Could not save the note. Please try again.') }
    finally { setBusy(false) }
  }

  return <section className="card mb-6 border-emerald-200 print:hidden" aria-labelledby="review-title">
    <h3 id="review-title" className="section-title flex items-center gap-2"><Stethoscope className="w-4 h-4 text-emerald-700" />Clinician review</h3>
    {reviews.length > 0 && <div className="mb-4"><ReviewList reviews={reviews} /></div>}
    <form onSubmit={save}>
      <label htmlFor="review-note" className="block text-sm font-medium text-slate-700 mb-2">Add a note for the patient</label>
      <textarea id="review-note" value={note} onChange={e => setNote(e.target.value)} maxLength={4000} rows={3}
        placeholder="For example: please book an in-person skin check." className="w-full rounded-xl border border-slate-300 px-3 py-2 mb-3" />
      <div className="flex items-center gap-3">
        <button disabled={busy || !note.trim()} className="btn-primary disabled:opacity-50">{busy ? 'Saving…' : 'Save note'}</button>
        <span role="status" className="text-sm text-muted">{status}</span>
      </div>
    </form>
  </section>
}
