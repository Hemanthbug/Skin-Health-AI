import { getTriage } from './triage.js'
import { rankedPredictions, conditionName } from './predictions.js'

export function downloadText(name, content, type = 'text/plain') {
  const url = URL.createObjectURL(new Blob([content], { type }))
  const a = document.createElement('a')
  a.href = url; a.download = name
  document.body.appendChild(a); a.click(); a.remove()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

function safetyLines(data) {
  const alert = data.safety_alert
  if (!alert) return []
  const checked = (alert.warning_signs || []).filter(s => (data.safety_checks || []).includes(s.key))
  const urgent = alert.triggered || checked.length > 0
  return ['', 'SKIN CANCER SAFETY CHECK',
    urgent ? `ACTION: ${alert.next_step}` : 'The model did not flag melanoma. This does not mean the spot is harmless.',
    ...(alert.reasons || []),
    checked.length ? 'Warning signs reported by the user:' : 'Warning signs reported by the user: none ticked',
    ...checked.map(s => `- ${s.label}`),
    alert.model_limit, `Rule: ${alert.rule_version}. Source: ${alert.source}`]
}

export function buildReport(data) {
  const triage = getTriage(data)
  return [
    'SKIN HEALTH AI — IMAGE ANALYSIS (NOT A DIAGNOSIS)',
    `Analysis: #${data.analysis_id}`, `Date: ${new Date(data.created_at).toLocaleString()}`,
    `Input: ${data.input_type}`, `Model version: ${data.model_info?.version || 'Not recorded'}`,
    `Tracking label: ${data.journal?.tracking_label || 'Not recorded'}`,
    '', 'POSSIBLE CONDITIONS — UNCONFIRMED MODEL OUTPUT',
    `Model certainty: ${data.prediction?.certainty?.title || 'Unconfirmed result'}. ${data.prediction?.certainty?.message || ''}`.trim(),
    ...rankedPredictions(data).map(p => `${conditionName(p.class_name)}: ${(p.confidence * 100).toFixed(1)}% model score`),
    'Scores are uncalibrated class rankings, not diagnostic accuracy, disease probability or severity.',
    'This report is not a prescription. No medicine is selected from the image.',
    ...safetyLines(data),
    '', 'NEXT STEP', triage.next_step,
    '', 'GENERAL SYMPTOM GUIDANCE', triage.symptom_note,
    triage.emergency_advice, triage.prompt_advice, `Source: ${triage.guidance_source}`,
    '', 'YOUR OBSERVATIONS', data.journal?.notes || 'None recorded',
    '', 'LIMITATIONS',
    'This app cannot diagnose a condition or establish that it is harmless. Model scores and heatmaps do not determine urgency.',
    'The current model has not passed clinical triage validation. Do not delay care based on this report.',
  ].join('\n')
}

export function exportReport(data) {
  downloadText(`skin-health-analysis-${data.analysis_id}.txt`, buildReport(data))
}

export function buildHistoryCsv(items) {
  const rows = [['Analysis', 'Date', 'Tracking label', 'Model suggestion (unconfirmed)', 'Review status', 'Observations'],
    ...items.map(r => [r.analysis_id, r.created_at, r.journal?.tracking_label || '', r.predicted_class || '', getTriage(r).label, r.journal?.notes || ''])]
  const cell = value => '"' + String(value ?? '').replace(/^[\s]*[=+@\-]/, "'$&").replaceAll('"', '""') + '"'
  return rows.map(row => row.map(cell).join(',')).join('\n')
}
