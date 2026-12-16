import { useEffect, useState } from 'react'
import { useParams, useLocation, Link } from 'react-router-dom'
import { getAnalysis, getCase } from '../api/client'
import Navbar from '../components/Navbar'
import ExplanationPanel from '../components/ExplanationPanel'
import AnalysisJournal from '../components/AnalysisJournal'
import PredictionSummary from '../components/PredictionSummary'
import MedicineLibrary from '../components/MedicineLibrary'
import SafetyAlert from '../components/SafetyAlert'
import SharePanel from '../components/SharePanel'
import ReviewPanel from '../components/ReviewPanel'
import { exportReport } from '../utils/reports'
import { getTriage } from '../utils/triage'
import { ArrowLeft, ArrowRight, Download, Printer, AlertTriangle } from 'lucide-react'

// clinician=true: a case a patient shared with the signed-in clinician (read-only + notes).
export default function Result({ clinician = false }) {
  const { id } = useParams()
  const location = useLocation()
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [signs, setSigns] = useState([])
  useEffect(() => {
    let active = true
    setLoading(true); setData(null); setError(''); setSigns([])
    ;(clinician ? getCase : getAnalysis)(id).then(r => { if (active) setData(r.data) }).catch(() => {
      if (!active) return
      if (String(location.state?.result?.analysis_id) === id) setData(location.state.result)
      else setError('Could not load this analysis. Please try again.')
    }).finally(() => { if (active) setLoading(false) })
    return () => { active = false }
  }, [id, location.state, clinician])

  if (loading) return <div className="min-h-screen bg-surface"><Navbar /><main role="status" className="max-w-5xl mx-auto px-6 py-20 text-center"><span className="spinner text-primary" /><p className="text-muted mt-3">Preparing your analysis…</p></main></div>
  if (error || !data) return <div className="min-h-screen bg-surface"><Navbar /><main className="max-w-2xl mx-auto px-6 py-20 text-center"><p role="alert" className="text-red-700 mb-4">{error || 'Result unavailable.'}</p><Link to={clinician ? '/clinician' : '/history'} className="btn-outline">{clinician ? 'Back to shared cases' : 'Back to history'}</Link></main></div>
  const triage = getTriage(data)
  const alert = data.safety_alert
  const spotAlert = Boolean(alert?.triggered || signs.length)
  const reportData = { ...data, safety_checks: signs }
  const toggleSign = key => setSigns(s => s.includes(key) ? s.filter(k => k !== key) : [...s, key])
  const safety = <SafetyAlert alert={alert} checked={signs} onToggle={toggleSign} />
  return <div className="min-h-screen bg-surface"><Navbar />
    <main className="analysis-workspace max-w-5xl mx-auto px-4 sm:px-6 py-8">
      <header className="flex flex-wrap items-center justify-between gap-4 mb-7">
        <div><Link to={clinician ? '/clinician' : '/history'} className="inline-flex items-center gap-1.5 text-sm text-muted hover:text-primary mb-3 print:hidden"><ArrowLeft className="w-4 h-4" />{clinician ? 'Shared cases' : 'Your history'}</Link>
          <h1 className="text-2xl font-bold tracking-tight">{clinician ? 'Shared case' : 'Your skin analysis'}</h1>
          <p className="text-xs text-muted mt-1">Analysis #{data.analysis_id} · {data.input_type === 'video' ? 'Video' : 'Photo'} · {new Date(data.created_at).toLocaleString()}</p></div>
        <span className="text-xs bg-blue-50 text-blue-700 rounded-full px-3 py-2">Experimental result · not a diagnosis</span>
      </header>
      {alert?.triggered && safety}
      <PredictionSummary data={data} />
      {!alert?.triggered && safety}
      <p className="rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900 mb-6">The model can be wrong, even with a high score. Confirm the condition before choosing treatment. A photo alone cannot establish a diagnosis or whether medical care is unnecessary.</p>
      <ExplanationPanel data={data} onUpdated={explainability => setData(d => ({ ...d, explainability }))} />
      <MedicineLibrary key={data.analysis_id} data={reportData} spotAlert={spotAlert} />
      <div className="flex flex-wrap gap-2 mb-6 print:hidden">
        <button className="btn-outline flex items-center gap-2 text-sm" onClick={() => exportReport(reportData)}><Download className="w-4 h-4" />Download analysis report</button>
        <button className="editor-secondary" onClick={() => window.print()}><Printer className="w-4 h-4" />Print / Save PDF</button>
      </div>
      <section className="grid sm:grid-cols-2 gap-4 mb-6" aria-label="Symptom-based guidance">
        <div className="rounded-xl border border-red-200 bg-red-50 p-5"><h2 className="text-sm font-semibold text-red-900 flex items-center gap-2"><AlertTriangle className="w-4 h-4" />Emergency symptoms</h2><p className="text-sm text-red-900 mt-2 leading-relaxed">{triage.emergency_advice}</p></div>
        <div className="rounded-xl border border-slate-200 bg-white p-5"><h2 className="text-sm font-semibold">Symptoms that need attention</h2><p className="text-sm text-slate-700 mt-2 leading-relaxed">{triage.prompt_advice}</p></div>
        <p className="sm:col-span-2 text-xs text-muted">{triage.symptom_note} <a className="text-primary underline" href={triage.guidance_source} target="_blank" rel="noreferrer">American Academy of Dermatology guidance</a></p>
      </section>
      {clinician
        ? <ReviewPanel key={data.analysis_id} analysisId={data.analysis_id} />
        : <>
          <SharePanel key={`share-${data.analysis_id}`} analysisId={data.analysis_id} />
          <AnalysisJournal key={data.analysis_id} data={data} onSaved={journal => setData(d => ({ ...d, journal }))} />
        </>}
      <p className="text-xs text-muted mb-6">Research use only. Model rankings are hypotheses; medicine labels are general information. Neither is a diagnosis or personal prescription.</p>
      {!clinician && <div className="flex flex-wrap gap-3 print:hidden"><Link to="/upload" className="btn-primary inline-flex items-center gap-2">New analysis<ArrowRight className="w-4 h-4" /></Link><Link to="/history" className="editor-secondary">Compare saved observations</Link></div>}
    </main>
  </div>
}
