import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell } from 'recharts'

export default function ShapChart({ factors = [], imageUrl }) {
  if (!factors.length && !imageUrl) return null

  // If the backend already saved a PNG, show it; otherwise render Recharts
  if (imageUrl) {
    return (
      <div className="card">
        <h3 className="section-title">SHAP Feature Importance</h3>
        <p className="text-xs text-muted mb-3">
          Which environmental and clinical factors influenced this prediction most.
          Red = increases risk prediction. Blue = decreases.
        </p>
        <img src={imageUrl} alt="SHAP feature importance chart"
          className="w-full rounded-lg border border-border" />
      </div>
    )
  }

  const data = [...factors]
    .sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact))
    .map(f => ({ name: f.feature, value: parseFloat(f.impact.toFixed(4)) }))

  const CustomTooltip = ({ active, payload }) => {
    if (!active || !payload?.length) return null
    const d = payload[0]
    return (
      <div className="bg-white border border-border rounded-lg p-3 shadow-lift text-sm">
        <p className="font-medium text-slate-800">{d.payload.name}</p>
        <p className={`font-semibold ${d.value >= 0 ? 'text-red-600' : 'text-blue-600'}`}>
          Impact: {d.value >= 0 ? '+' : ''}{d.value.toFixed(4)}
        </p>
      </div>
    )
  }

  return (
    <div className="card">
      <h3 className="section-title">SHAP Feature Importance</h3>
      <p className="text-xs text-muted mb-4">
        Which factors most influenced this prediction.
        Red = increases risk prediction. Blue = decreases.
      </p>
      <div className="h-56">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} layout="vertical" margin={{ left: 24, right: 32 }}>
            <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#f1f5f9" />
            <XAxis type="number" tick={{ fontSize: 11 }} tickFormatter={v => v.toFixed(3)} />
            <YAxis type="category" dataKey="name" width={140} tick={{ fontSize: 11 }} />
            <Tooltip content={<CustomTooltip />} />
            <Bar dataKey="value" radius={[0, 4, 4, 0]} maxBarSize={22}>
              {data.map((entry, i) => (
                <Cell key={i} fill={entry.value >= 0 ? '#ef4444' : '#3b82f6'} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}
