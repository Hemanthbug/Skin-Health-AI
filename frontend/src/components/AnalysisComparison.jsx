import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { getAnalysis } from '../api/client'
import { rankedPredictions, conditionName } from '../utils/predictions'

export default function AnalysisComparison({ ids }) {
  const [records, setRecords] = useState([])
  const [error, setError] = useState('')
  useEffect(() => {
    let active = true
    setRecords([]); setError('')
    Promise.all(ids.map(id => getAnalysis(id))).then(results => {
      if (active) setRecords(results.map(r => r.data).sort((a,b) => new Date(a.created_at)-new Date(b.created_at)))
    }).catch(() => { if (active) setError('Could not load comparison. Select the analyses again to retry.') })
    return () => { active = false }
  }, [ids.join(',')])
  return <section className="card mb-6">
    <h2 className="section-title">Follow-up comparison</h2>
    <p className="text-sm text-muted mb-4">Compare photos and your observations of the same area. These records do not establish healing or worsening.</p>
    {error && <p role="alert" className="text-red-700">{error}</p>}
    {!error && !records.length && <p role="status" className="text-muted">Loading comparison…</p>}
    {records.length === 2 && records[0].model_info?.version !== records[1].model_info?.version && <p className="text-sm text-amber-800 bg-amber-50 rounded-lg p-3 mb-4">These analyses used different model versions. Neither model establishes clinical urgency.</p>}
    <div className="grid sm:grid-cols-2 gap-5">{records.map(r => <article key={r.analysis_id} className="rounded-xl border border-slate-200 p-4">
      <Link to={`/result/${r.analysis_id}`} className="font-semibold text-primary">Analysis #{r.analysis_id}</Link>
      <p className="text-xs text-muted mt-1">{new Date(r.created_at).toLocaleString()}</p>
      <p className="font-medium text-slate-800 mt-3">{r.journal?.tracking_label || 'No tracking label'}</p>
      {r.explainability?.model_input_url ? <img src={r.explainability.model_input_url} alt={`Model input for analysis ${r.analysis_id}`} className="h-52 w-full object-contain rounded-xl bg-slate-50 mt-3" /> : <p className="text-sm text-muted py-6">Input preview unavailable for this older analysis.</p>}
      <p className="mt-3 text-sm">Model suggestion (unconfirmed): {rankedPredictions(r)[0] ? conditionName(rankedPredictions(r)[0].class_name) : 'Unavailable'}</p>
      <p className="text-sm text-slate-700 mt-3 whitespace-pre-wrap">{r.journal?.notes || 'No observations saved.'}</p>
    </article>)}</div>
  </section>
}
