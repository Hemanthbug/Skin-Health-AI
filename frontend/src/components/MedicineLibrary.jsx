import { useState } from 'react'
import { BookOpen, ExternalLink } from 'lucide-react'
import { MEDICINES } from '../utils/medicines'
import { exportReport } from '../utils/reports'

export default function MedicineLibrary({ data, spotAlert = false }) {
  const [selected, setSelected] = useState('')
  const [failedImage, setFailedImage] = useState(false)
  const medicine = MEDICINES.find(m => m.id === selected)
  return <section className="card mb-6" aria-labelledby="medicine-title">
    <p className="text-xs uppercase font-semibold text-primary tracking-wider mb-2">Your next step</p>
    <h2 id="medicine-title" className="section-title flex gap-2 items-center"><BookOpen className="w-5 h-5" />Which medicine should I use?</h2>
    <p className="text-base font-medium text-slate-800 mb-2">This photo does not give us enough reliable information to choose a medicine for you.</p>
    <p className="text-sm text-slate-600 mb-4">You do not need to choose between the medicines in this app. The disease names above are computer guesses. Do not start a medicine based only on those guesses.</p>
    <div className="rounded-xl bg-blue-50 border border-blue-100 p-4 mb-5">
      <h3 className="font-semibold text-sm mb-2">Show your photo and report to a pharmacist or clinician</h3>
      <p className="text-sm text-slate-700">Ask: “Can you help check what this is and which treatment is safe for me?” Tell them your age, allergies, medicines you take, and if you are pregnant or breastfeeding. A pharmacist may recommend a clinician’s assessment.</p>
      {data && <button onClick={() => exportReport(data)} className="btn-primary mt-4 print:hidden">Save report to show them</button>}
      <p className="text-xs text-slate-600 mt-2">Saving downloads a file. It does not send the report or book an appointment. If you have the warning symptoms below, seek help without waiting for a report review.</p>
    </div>
    {spotAlert ? <p className="border-t border-slate-200 pt-4 text-sm text-red-900">Medicine examples are hidden because this spot should be checked for skin cancer first. Do not put creams or other treatments on it until a doctor has looked at it.</p> :
    <details className="border-t border-slate-200 pt-4 print:hidden">
    <summary className="cursor-pointer text-sm font-medium">Optional: learn about two example medicines</summary>
    <p className="text-sm text-muted my-4">These are US medicine-label examples, not treatments selected for you. This is a small reference library, not a list of all treatments.</p>
    <label className="block text-sm font-medium" htmlFor="medicine-reference">Medicine label to read (not a treatment choice)</label>
    <select id="medicine-reference" value={selected} onChange={e => { setSelected(e.target.value); setFailedImage(false) }} className="mt-2 mb-5 w-full border border-slate-300 rounded-xl p-3 bg-white">
      <option value="">Select a medicine reference…</option>
      {MEDICINES.map(m => <option key={m.id} value={m.id}>{m.name} — {m.category}</option>)}
    </select>
    {medicine && <article key={medicine.id} className="grid md:grid-cols-[minmax(0,0.8fr)_minmax(0,1.4fr)] gap-6">
      <figure>
        {failedImage ? <p className="p-6 bg-slate-50 rounded-xl text-sm">Packaging image unavailable. Use the source link below.</p> : <a href={medicine.image} target="_blank" rel="noreferrer" aria-label={`Open full packaging label for ${medicine.name}`}><img src={medicine.image} onError={() => setFailedImage(true)} alt={`Published packaging label: ${medicine.name}, NDC ${medicine.ndc}`} className="w-full h-64 object-contain rounded-xl border border-slate-200 bg-white p-3" /></a>}
        <figcaption className="text-xs text-muted mt-2">DailyMed packaging artwork · {medicine.labeler}<br />NDC {medicine.ndc}. Packaging can change; match the ingredient, strength and product label.</figcaption>
      </figure>
      <div className="space-y-4 text-sm">
        <h3 className="font-semibold text-lg">{medicine.name}</h3>
        <div><h4 className="font-semibold mb-1">Labelled use</h4><p className="text-slate-600">{medicine.uses}</p></div>
        <div><h4 className="font-semibold mb-1">How the label describes use</h4><p className="text-slate-600 leading-relaxed">{medicine.directions}</p></div>
        <div><h4 className="font-semibold mb-1">Warnings and when to stop</h4><p className="text-slate-600 leading-relaxed">{medicine.warnings}</p></div>
        <a href={medicine.source} target="_blank" rel="noreferrer" className="text-primary underline inline-flex items-center gap-1">Read the complete DailyMed label<ExternalLink className="w-3 h-3" /></a>
        <p className="text-xs text-muted">Source checked {medicine.checked}. Read the complete current label, including inactive ingredients, before use. This library does not verify availability or recall status.</p>
      </div>
    </article>}
    </details>}
    <p className="text-xs text-muted mt-4">Prescription treatments require a licensed prescriber’s assessment. The app cannot issue a prescription or decide that medical care is unnecessary.</p>
  </section>
}
