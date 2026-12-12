import { CheckCircle2, HelpCircle, Info } from 'lucide-react'
import { rankedPredictions, conditionName } from '../utils/predictions'

const CERTAINTY_STYLE = {
  confident: ['border-emerald-200 bg-emerald-50 text-emerald-900', CheckCircle2],
  not_sure: ['border-amber-200 bg-amber-50 text-amber-900', HelpCircle],
  uncalibrated: ['border-slate-200 bg-slate-50 text-slate-800', Info],
}

function Certainty({ data, top }) {
  const c = data.prediction?.certainty || { status: 'uncalibrated', title: 'Unconfirmed result', message: 'This saved analysis was not checked against a tested confidence level. Treat every condition below as unconfirmed.' }
  const [style, Icon] = CERTAINTY_STYLE[c.status] || CERTAINTY_STYLE.uncalibrated
  return <div className={`rounded-xl border p-4 mb-5 ${style}`}>
    <p className="font-semibold flex items-center gap-2"><Icon className="w-5 h-5 shrink-0" />
      {c.status === 'confident' && top ? `Likely match: ${conditionName(top.class_name)}` : c.title}</p>
    <p className="text-sm mt-1 leading-relaxed">{c.message}</p>
  </div>
}

export default function PredictionSummary({ data }) {
  const rows = rankedPredictions(data)
  const image = data.explainability?.model_input_url
  return <section className="card mb-6" aria-labelledby="prediction-title">
    <div className="grid md:grid-cols-[minmax(0,1fr)_minmax(0,1.4fr)] gap-6">
      <figure className="rounded-xl bg-slate-50 border border-slate-200 overflow-hidden">
        {image ? <img src={image} alt="Image crop analysed by the model" className="w-full h-72 object-contain p-3" /> : <p className="p-8 text-sm text-muted">Image preview unavailable for this saved analysis.</p>}
        <figcaption className="text-xs text-muted p-3 border-t border-slate-200">{data.input_type === 'video' ? 'Representative model input; the result combines sampled frames.' : 'Exact image crop used for analysis.'}</figcaption>
      </figure>
      <div>
        <p className="text-xs uppercase tracking-wider text-primary font-semibold mb-2">Image analysis · experimental</p>
        <h2 id="prediction-title" className="text-xl font-semibold">Possible skin conditions</h2>
        <p className="text-sm text-muted mt-2 mb-4">These are the model’s highest-ranked classes, not confirmed diagnoses. Conditions outside its training classes may be missed.</p>
        <Certainty data={data} top={rows[0]} />
        {rows.length ? <ol className="space-y-4">{rows.map((row, i) => <li key={row.class_name}>
          <div className="flex justify-between items-start gap-3 text-sm mb-2"><span className="font-medium">{i + 1}. {conditionName(row.class_name)}</span><span className="whitespace-nowrap text-slate-600">{(row.confidence * 100).toFixed(1)}% score</span></div>
          <div aria-hidden="true" className="h-2 rounded-full bg-slate-100 overflow-hidden"><div className={`h-2 rounded-full ${i === 0 ? 'bg-primary' : 'bg-slate-400'}`} style={{ width: `${row.confidence * 100}%` }} /></div>
        </li>)}</ol> : <p className="text-muted">No valid class scores were saved for this analysis.</p>}
        <p className="text-xs text-muted mt-5">A 49.9% model score is not 49.9% diagnostic accuracy or your chance of having that disease. Scores are uncalibrated and do not measure severity.</p>
      </div>
    </div>
  </section>
}
