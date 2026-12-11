import { useState } from 'react'
import { regenerateGradcam } from '../api/client'

export default function ExplanationPanel({ data, onUpdated }) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const explanation = data.explainability || {}
  const aligned = explanation.gradcam_version === 'aligned-input-v2'
  async function regenerate() {
    setBusy(true)
    setError('')
    try {
      const { data: result } = await regenerateGradcam(data.analysis_id)
      if (!result.success) throw new Error('Heatmap could not be generated.')
      onUpdated({ ...explanation, ...result })
    } catch (err) { setError(err.response?.data?.detail || 'Could not regenerate the heatmap. Please try again.') }
    finally { setBusy(false) }
  }
  return <section className="card mb-6">
    <div className="flex flex-wrap justify-between items-start gap-3 mb-4">
      <div><p className="text-xs font-semibold uppercase tracking-wider text-primary mb-1">Understand this output</p>
        <h3 className="text-lg font-semibold text-slate-800">What the model looked at</h3></div>
      {data.input_type === 'image' && <button onClick={regenerate} disabled={busy} className="btn-outline text-sm print:hidden">{busy ? 'Generating…' : 'Regenerate heatmap'}</button>}
    </div>
    {error && <p role="alert" className="text-red-700 mb-3">{error}</p>}
    <p className="text-sm text-muted mb-5">The model sees a 224 × 224 center crop. Red and yellow show stronger class activation, not a lesion boundary or proof that the predicted condition is present.</p>
    {!aligned ? <div className="rounded-xl bg-amber-50 border border-amber-200 p-5 text-sm text-amber-900">
      This saved heatmap used an older alignment method. {data.input_type === 'image' ? 'Regenerate it to compare activation against the exact model input.' : 'Upload the video again to generate aligned frame heatmaps.'}
    </div> : <div className="grid grid-cols-1 sm:grid-cols-2 gap-5">
      {[['Exact model input', explanation.model_input_url], ['Aligned class activation', explanation.gradcam_image_url]].map(([title, url]) =>
        <figure key={title} className="rounded-2xl border border-slate-200 overflow-hidden bg-slate-50">
          <figcaption className="text-sm font-medium text-slate-700 p-3 border-b border-slate-200">{title}</figcaption>
          {url ? <img src={url} alt={title} className="w-full object-contain h-72 p-3" /> : <p className="p-8 text-muted">Image unavailable</p>}
        </figure>)}
    </div>}
    {data.gradcam_frames?.length > 0 && <div className="grid grid-cols-3 gap-3 mt-4">{data.gradcam_frames.map((f,i) =>
      <figure key={i}><img src={f.overlay_url} alt={`Frame activation at ${f.timestamp_sec} seconds`} className="rounded-lg w-full" /><figcaption className="text-xs text-muted mt-1">{f.timestamp_sec}s</figcaption></figure>)}</div>}
    <div className="mt-5 rounded-xl bg-slate-50 border border-slate-200 p-4">
      <h4 className="font-medium text-slate-800 text-sm">Why environmental SHAP is unavailable</h4>
      <p className="text-sm text-muted mt-1">This classifier uses image pixels only. Weather and reference disease features do not influence its prediction, so they cannot be presented as explanations of that decision.</p>
    </div>
  </section>
}
