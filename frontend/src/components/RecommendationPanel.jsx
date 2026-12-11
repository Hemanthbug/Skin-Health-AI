import { getTriage } from '../utils/triage'
import RiskBadge from './RiskBadge'

// Never render saved disease-specific recommendations from legacy records.
export default function RecommendationPanel({ triage }) {
  const guidance = getTriage({ triage })
  return <section className="card space-y-4"><h3 className="section-title">Next steps</h3>
    <RiskBadge /><p className="text-sm text-slate-700">{guidance.summary}</p>
    <p className="text-sm text-slate-700">{guidance.next_step}</p>
  </section>
}
