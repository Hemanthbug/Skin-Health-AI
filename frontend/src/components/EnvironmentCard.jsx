import { Thermometer, Droplets, Sun, Wind, CloudRain } from 'lucide-react'
function RiskBadge({ risk }) {
  return <span className="text-xs text-slate-600">Weather context: {['low', 'medium', 'high'].includes(risk) ? risk : 'unavailable'}</span>
}

const FactorRow = ({ label, value, unit, risk, note }) => (
  <div className="flex items-start justify-between py-2.5 border-b border-slate-100 last:border-0">
    <div className="flex-1">
      <span className="text-sm font-medium text-slate-700">{label}</span>
      {note && <p className="text-xs text-muted mt-0.5 leading-tight">{note}</p>}
    </div>
    <div className="flex items-center gap-2 ml-3">
      <span className="text-sm font-semibold text-slate-800">
        {value != null ? `${typeof value === 'number' ? value.toFixed(1) : value} ${unit || ''}` : '—'}
      </span>
      <RiskBadge risk={risk} />
    </div>
  </div>
)

export default function EnvironmentCard({ env, loading }) {
  if (loading) return (
    <div className="card animate-pulse space-y-3">
      <div className="h-5 bg-slate-200 rounded w-40" />
      {[1,2,3].map(i => <div key={i} className="h-10 bg-slate-100 rounded" />)}
    </div>
  )

  if (!env) return (
    <div className="card text-center py-8 text-muted text-sm">
      No environmental data — enable location or enter your city above.
    </div>
  )

  const factors = env.factor_scores || []

  return (
    <div className="card">
      <div className="flex items-center justify-between mb-4">
        <h3 className="section-title mb-0">Environmental Conditions</h3>
        <div className="flex items-center gap-2">
          {env.city && <span className="text-sm text-muted">{env.city}</span>}
          <RiskBadge risk={env.environment_risk} size="md" />
        </div>
      </div>

      {/* Most influential */}
      {env.most_influential_factor && (
        <div className="bg-amber-50 border border-amber-200 rounded-lg px-4 py-2.5 mb-4 flex items-center gap-2">
          <Sun className="w-4 h-4 text-amber-600 flex-shrink-0" />
          <span className="text-sm text-amber-800">
            Most influential: <strong>{env.most_influential_factor}</strong>
          </span>
        </div>
      )}

      {/* Factor rows */}
      <div className="divide-y divide-slate-100">
        {factors.length > 0 ? factors.map(f => (
          <FactorRow key={f.factor}
            label={f.factor}
            value={f.value}
            unit=""
            risk={f.risk}
            note={f.note}
          />
        )) : (
          <>
            <FactorRow label="Temperature" value={env.temperature} unit="°C" risk="low" />
            <FactorRow label="Humidity"    value={env.humidity}    unit="%" risk="low" />
            <FactorRow label="UV Index"    value={env.uv_index}    unit="" risk="low" />
            <FactorRow label="AQI"         value={env.aqi}         unit="" risk="low" />
            <FactorRow label="PM2.5"       value={env.pm25}        unit="µg/m³" risk="low" />
          </>
        )}
      </div>

      {/* Skin advice */}
      {env.skin_advice?.length > 0 && (
        <div className="mt-4 space-y-2">
          <p className="text-xs font-semibold text-slate-500 uppercase tracking-wide">Skin Advice</p>
          {env.skin_advice.map((tip, i) => (
            <div key={i} className="flex items-start gap-2 text-sm text-slate-700">
              <span className="text-primary mt-0.5">•</span>
              <span>{tip}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
