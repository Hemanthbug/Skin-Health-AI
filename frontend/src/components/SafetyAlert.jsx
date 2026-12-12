import { AlertOctagon, ScanSearch } from 'lucide-react'

// Melanoma safety rule. The model part comes from the backend (data.safety_alert);
// the warning-sign part is answered by the person, because the model misses most
// melanomas in ordinary photos.
export default function SafetyAlert({ alert, checked, onToggle }) {
  if (!alert) return null
  const signs = alert.warning_signs || []
  const reported = signs.filter(s => checked.includes(s.key))
  const urgent = alert.triggered || reported.length > 0
  const Icon = urgent ? AlertOctagon : ScanSearch
  return <section role={urgent ? 'alert' : undefined} aria-labelledby="safety-title"
    className={`rounded-2xl border-2 p-5 sm:p-6 mb-6 ${urgent ? 'border-red-300 bg-red-50' : 'border-slate-200 bg-white'}`}>
    <h2 id="safety-title" className={`text-lg font-semibold flex items-center gap-2 ${urgent ? 'text-red-900' : ''}`}>
      <Icon className="w-5 h-5 shrink-0" />
      {urgent && !alert.triggered ? 'Have this spot checked for skin cancer' : alert.title}
    </h2>
    <p className={`text-sm mt-2 leading-relaxed ${urgent ? 'text-red-900' : 'text-slate-700'}`}>
      {alert.triggered ? alert.message
        : reported.length ? 'You reported a warning sign of melanoma, a serious skin cancer that is very treatable when found early. The model may have missed it.'
        : alert.message}
    </p>
    {alert.triggered && alert.reasons?.length > 0 && <ul className="text-xs text-red-800 mt-2 list-disc pl-5">{alert.reasons.map(r => <li key={r}>{r}</li>)}</ul>}
    {urgent && <p className="mt-3 rounded-xl bg-white border border-red-200 p-3 text-sm font-medium text-red-900">{alert.next_step}</p>}

    <fieldset className="mt-5">
      <legend className="text-sm font-semibold mb-2">Is this a mole, dark spot or growth? Tick anything that is true:</legend>
      <div className="grid sm:grid-cols-2 gap-2">
        {signs.map(s => <label key={s.key} className={`flex items-start gap-2 rounded-lg border p-2.5 text-sm cursor-pointer ${checked.includes(s.key) ? 'border-red-300 bg-white' : 'border-slate-200 bg-white/70'}`}>
          <input type="checkbox" className="mt-0.5" checked={checked.includes(s.key)} onChange={() => onToggle(s.key)} />
          <span>{s.label}</span>
        </label>)}
      </div>
    </fieldset>
    <p className="text-xs text-muted mt-3">{alert.model_limit} Your answers stay on this page and in the report you save; they are not sent anywhere. <a className="text-primary underline" href={alert.source} target="_blank" rel="noreferrer">AAD: signs of melanoma</a></p>
  </section>
}
