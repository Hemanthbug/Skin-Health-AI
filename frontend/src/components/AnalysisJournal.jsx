import { useState } from 'react'
import { saveJournal } from '../api/client'

export default function AnalysisJournal({ data, onSaved }) {
  const [label, setLabel] = useState(data.journal?.tracking_label || '')
  const [notes, setNotes] = useState(data.journal?.notes || '')
  const [status, setStatus] = useState('')
  const [busy, setBusy] = useState(false)
  async function save(e) {
    e.preventDefault()
    setBusy(true)
    setStatus('')
    try {
      const result = await saveJournal(data.analysis_id, { tracking_label: label, notes })
      onSaved(result.data)
      setStatus('Observations saved.')
    } catch { setStatus('Could not save. Please try again.') }
    finally { setBusy(false) }
  }
  return <form onSubmit={save} className="card mb-6 print:hidden">
    <h3 className="section-title">Follow-up journal</h3>
    <p className="text-sm text-muted mb-4">Use the same label for photos of the same area. Record your own observations; model scores do not measure healing.</p>
    <label className="block text-sm font-medium text-slate-700 mb-2" htmlFor="tracking-label">Area or tracking label</label>
    <input id="tracking-label" value={label} onChange={e => setLabel(e.target.value)} maxLength={100}
      placeholder="For example: lower lip" className="w-full rounded-xl border border-slate-300 px-3 py-2 mb-4" />
    <label className="block text-sm font-medium text-slate-700 mb-2" htmlFor="analysis-notes">Your observations</label>
    <textarea id="analysis-notes" value={notes} onChange={e => setNotes(e.target.value)} maxLength={2000} rows={3}
      placeholder="What changed since the previous photo?" className="w-full rounded-xl border border-slate-300 px-3 py-2 mb-3" />
    <div className="flex items-center gap-3"><button disabled={busy} className="btn-primary disabled:opacity-50">{busy ? 'Saving…' : 'Save observations'}</button>
    <span role="status" className="text-sm text-muted">{status}</span></div>
  </form>
}
