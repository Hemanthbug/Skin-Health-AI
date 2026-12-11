// Scores rank known training classes. They are not calibrated disease probabilities.
export function rankedPredictions(data) {
  const p = data?.prediction || data || {}
  const candidates = [
    { class_name: p.predicted_class, confidence: p.confidence },
    ...(Array.isArray(p.top_3_predictions) ? p.top_3_predictions : []),
  ]
  const seen = new Set()
  return candidates.filter(row => {
    if (typeof row?.class_name !== 'string' || !row.class_name.trim() ||
        typeof row.confidence !== 'number' || !Number.isFinite(row.confidence) ||
        row.confidence < 0 || row.confidence > 1 || seen.has(row.class_name)) return false
    seen.add(row.class_name)
    return true
  }).sort((a, b) => b.confidence - a.confidence).slice(0, 3)
}

export function conditionName(name) { return name.replaceAll('_', ' ') }
