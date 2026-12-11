import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { useAuth } from '../hooks/useAuth'
import { getHistory, getEnvByLocation } from '../api/client'
import Navbar from '../components/Navbar'
import {
  Upload, Activity, Clock, MapPin, Thermometer,
  Droplets, Wind, Sun, CheckCircle, Loader, AlertCircle, RefreshCw
} from 'lucide-react'

// ── Compact inline environment panel ─────────────────────────────
function EnvPanel({ env, status, onRetry }) {

  if (status === 'idle' || status === 'error') return (
    <div className="card"><p className="text-sm text-muted mb-3">{status === 'error' ? 'Weather is unavailable right now. Try again later.' : 'View local conditions. Location is optional and does not affect the image classifier.'}</p>
      <button onClick={onRetry} className="btn-outline w-full">Use my location</button></div>
  )

  if (status === 'requesting'  || status === 'loading') return (
    <div className="card">
      <div className="flex items-center gap-3 text-sm text-blue-700">
        <Loader className="w-4 h-4 animate-spin flex-shrink-0" />
        <span>
          {status === 'requesting'
            ? 'Waiting for location permission…'
            : 'Fetching environmental data…'}
        </span>
      </div>
    </div>
  )

  if (status === 'denied') return (
    <div className="card">
      <div className="flex items-start gap-2 mb-3">
        <AlertCircle className="w-4 h-4 text-amber-500 flex-shrink-0 mt-0.5" />
        <div>
          <p className="text-sm font-medium text-slate-700">Location access denied</p>
          <p className="text-xs text-muted mt-0.5">
            Allow location in your browser to see real-time environmental risk for your area.
          </p>
        </div>
      </div>
      <button onClick={onRetry}
        className="btn-outline w-full flex items-center justify-center gap-2 text-sm py-2">
        <RefreshCw className="w-3.5 h-3.5" /> Allow location & retry
      </button>
    </div>
  )

  if (!env) return null

  const riskColor = {
    low:    'bg-green-100 text-green-800 border-green-200',
    medium: 'bg-yellow-100 text-yellow-800 border-yellow-200',
    high:   'bg-red-100 text-red-800 border-red-200',
  }[env.environment_risk] || 'bg-slate-100 text-slate-700 border-slate-200'

  return (
    <div className="card">
      {/* Header */}
      <div className="flex items-center justify-between mb-4">
        <div className="flex items-center gap-2">
          <CheckCircle className="w-4 h-4 text-success" />
          <div>
            <p className="text-sm font-semibold text-slate-800">
              {env.city || 'Your location'}
            </p>
            <p className="text-xs text-muted">{env.weather_condition || 'Current conditions'}</p>
          </div>
        </div>
        <span className={`text-xs font-semibold px-2.5 py-1 rounded-full border ${riskColor}`}>
          {(env.environment_risk || 'low').toUpperCase()} RISK
        </span>
      </div>

      {/* Metrics grid */}
      <div className="grid grid-cols-2 gap-2 mb-3">
        {[
          { icon: Thermometer, label: 'Temperature', value: env.temperature != null ? `${env.temperature.toFixed(1)}°C` : '—', color: 'text-orange-500' },
          { icon: Droplets,    label: 'Humidity',    value: env.humidity    != null ? `${env.humidity.toFixed(0)}%`    : '—', color: 'text-blue-500'   },
          { icon: Sun,         label: 'UV Index',    value: env.uv_index    != null ? env.uv_index.toFixed(1)           : '—', color: 'text-yellow-500' },
          { icon: Wind,        label: 'AQI',         value: env.aqi         != null ? env.aqi                           : '—', color: 'text-slate-500'  },
          { icon: Wind,        label: 'PM2.5',       value: env.pm25        != null ? `${env.pm25.toFixed(0)} µg`       : '—', color: 'text-purple-500' },
          { icon: Wind,        label: 'PM10',        value: env.pm10        != null ? `${env.pm10.toFixed(0)} µg`       : '—', color: 'text-indigo-500' },
        ].map(({ icon: Icon, label, value, color }) => (
          <div key={label} className="flex items-center gap-2 bg-slate-50 rounded-lg px-3 py-2">
            <Icon className={`w-3.5 h-3.5 flex-shrink-0 ${color}`} />
            <div className="min-w-0">
              <p className="text-xs text-muted leading-none">{label}</p>
              <p className="text-sm font-semibold text-slate-800 mt-0.5">{value}</p>
            </div>
          </div>
        ))}
      </div>

      {/* Most influential factor */}
      {env.most_influential_factor && (
        <div className="flex items-center gap-2 bg-amber-50 border border-amber-200 rounded-lg px-3 py-2">
          <Sun className="w-3.5 h-3.5 text-amber-500 flex-shrink-0" />
          <p className="text-xs text-amber-800">
            Key skin factor: <strong>{env.most_influential_factor}</strong>
          </p>
        </div>
      )}

      {/* Skin advice */}
      {env.skin_advice?.length > 0 && (
        <div className="mt-3 space-y-1">
          {env.skin_advice.slice(0, 2).map((tip, i) => (
            <p key={i} className="text-xs text-muted flex items-start gap-1.5">
              <span className="text-primary mt-0.5">•</span> {tip}
            </p>
          ))}
        </div>
      )}

      <button onClick={onRetry}
        className="flex items-center gap-1 text-xs text-muted hover:text-primary mt-3 transition-colors">
        <RefreshCw className="w-3 h-3" /> Refresh
      </button>
    </div>
  )
}

// ── Main Dashboard ────────────────────────────────────────────────
export default function Dashboard() {
  const { user }  = useAuth()
  const [history,  setHistory]  = useState([])
  const [env,      setEnv]      = useState(null)
  const [locStatus, setLocStatus] = useState('idle')
  const [histLoad, setHistLoad] = useState(true)

  // Load history
  useEffect(() => {
    getHistory(1, 5)
      .then(r => setHistory(r.data.items || []))
      .catch(() => {})
      .finally(() => setHistLoad(false))
  }, [])


  const requestLocation = () => {
    if (!navigator.geolocation) { setLocStatus('denied'); return }
    setLocStatus('requesting')
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        setLocStatus('loading')
        getEnvByLocation(pos.coords.latitude, pos.coords.longitude)
          .then(r => { setEnv(r.data); setLocStatus('done') })
          .catch(() => setLocStatus('error'))
      },
      () => setLocStatus('denied'),
      { timeout: 10000, maximumAge: 300000 }
    )
  }

  return (
    <div className="min-h-screen bg-surface">
      <Navbar />
      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">

        {/* Welcome */}
        <div className="mb-6">
          <h1 className="text-2xl font-bold text-slate-800">
            Welcome back, {user?.name?.split(' ')[0]} 👋
          </h1>
          <p className="text-muted text-sm mt-1">Your AI-powered skin health dashboard</p>
        </div>

        {/* CTA */}
        <div className="bg-gradient-to-r from-primary to-blue-700 rounded-2xl p-6 mb-6 text-white flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
          <div>
            <h2 className="text-lg font-semibold">Ready to analyse?</h2>
            <p className="text-blue-200 text-sm mt-1">
              Upload a skin image or video to get your AI analysis with aligned heatmaps and a follow-up journal.
            </p>
          </div>
          <Link to="/upload"
            className="flex-shrink-0 flex items-center gap-2 bg-white text-primary font-semibold px-5 py-2.5 rounded-xl hover:bg-blue-50 transition-colors whitespace-nowrap">
            <Upload className="w-4 h-4" /> Start Analysis
          </Link>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">

          {/* Left — Environmental panel */}
          <div className="lg:col-span-1">
            <div className="flex items-center gap-2 mb-3">
              <MapPin className="w-4 h-4 text-primary" />
              <h3 className="font-semibold text-slate-800">Environmental Conditions</h3>
            </div>
            <EnvPanel env={env} status={locStatus} onRetry={requestLocation} />
          </div>

          {/* Right — Recent analyses */}
          <div className="lg:col-span-2 card">
            <div className="flex items-center justify-between mb-4">
              <h3 className="section-title mb-0">Recent Analyses</h3>
              <Link to="/history" className="text-sm text-primary hover:underline">View all</Link>
            </div>

            {histLoad ? (
              <div className="animate-pulse space-y-3">
                {[1,2,3].map(i => <div key={i} className="h-14 bg-slate-100 rounded-lg" />)}
              </div>
            ) : history.length === 0 ? (
              <div className="text-center py-10">
                <Activity className="w-10 h-10 text-slate-200 mx-auto mb-3" />
                <p className="text-muted text-sm">No analyses yet.</p>
                <Link to="/upload" className="text-primary text-sm hover:underline mt-1 inline-block">
                  Upload your first image →
                </Link>
              </div>
            ) : (
              <div className="space-y-2">
                {history.map(item => (
                  <Link key={item.analysis_id} to={`/result/${item.analysis_id}`}
                    className="flex items-center justify-between p-3 rounded-xl hover:bg-slate-50 transition-colors border border-transparent hover:border-border">
                    <div className="flex-1 min-w-0">
                      <p className="text-sm font-medium text-slate-800 truncate">
                        {item.predicted_class?.replaceAll('_', ' ') || item.journal?.tracking_label || `Analysis #${item.analysis_id}`}
                      </p>
                      <p className="text-xs text-muted mt-0.5">
                        {item.input_type} · {new Date(item.created_at).toLocaleDateString()}
                      </p>
                    </div>
                    <div className="flex items-center gap-3 ml-3">
                      <span className="text-xs text-muted">Unconfirmed model suggestion</span>
                    </div>
                  </Link>
                ))}
              </div>
            )}
          </div>
        </div>
      </main>
    </div>
  )
}
