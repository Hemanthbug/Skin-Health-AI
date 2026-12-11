import { Link } from 'react-router-dom'
import { Activity, Shield, Zap, Globe, ArrowRight, CheckCircle } from 'lucide-react'

const features = [
  { icon: Zap,    title: 'ConvNeXt Deep Learning', desc: 'Explore a research classifier trained on 19 image categories.' },
  { icon: Globe,  title: 'Real-Time Environment', desc: 'View local UV, AQI, humidity, and PM2.5 separately from image predictions.' },
  { icon: Shield, title: 'Grad-CAM Explainability', desc: 'Compare class activation with the exact image crop seen by the model.' },
  { icon: Activity, title: 'Follow-up Journal', desc: 'Save observations, compare analyses, and export a report.' },
]

const diseases = [
  'Acne & Rosacea', 'Eczema', 'Psoriasis', 'Melanoma', 'Atopic Dermatitis',
  'Fungal Infections', 'Vasculitis', 'Lupus', 'Urticaria', 'Cellulitis',
]

export default function Landing() {
  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-900 via-blue-950 to-slate-900 text-white">
      {/* Nav */}
      <nav className="max-w-7xl mx-auto px-6 py-5 flex items-center justify-between">
        <div className="flex items-center gap-2 font-bold text-xl">
          <div className="w-8 h-8 bg-primary rounded-lg flex items-center justify-center">
            <Activity className="w-5 h-5" />
          </div>
          SkinHealth AI
        </div>
        <div className="flex items-center gap-3">
          <Link to="/login"  className="text-sm text-slate-300 hover:text-white transition-colors px-3 py-2">Sign in</Link>
          <Link to="/signup" className="btn-primary text-sm">Get started</Link>
        </div>
      </nav>

      {/* Hero */}
      <section className="max-w-5xl mx-auto px-6 py-24 text-center">
        <div className="inline-flex items-center gap-2 bg-blue-900/40 border border-blue-700/50 rounded-full px-4 py-1.5 text-sm text-blue-300 mb-8">
          <Zap className="w-3.5 h-3.5" /> AI-powered · Explainable · Real-time environmental analysis
        </div>
        <h1 className="text-5xl sm:text-6xl font-bold leading-tight mb-6 bg-gradient-to-r from-white via-blue-100 to-blue-300 bg-clip-text text-transparent">
          Intelligent Skin Health Analysis
        </h1>
        <p className="text-xl text-slate-400 max-w-2xl mx-auto mb-10 leading-relaxed">
          Upload a skin image or video. Get AI-powered condition analysis with Grad-CAM heatmaps,
          saved observations, and follow-up comparisons in one workspace.
        </p>
        <div className="flex flex-col sm:flex-row items-center justify-center gap-4">
          <Link to="/signup" className="btn-primary flex items-center gap-2 text-base px-6 py-3">
            Start free analysis <ArrowRight className="w-4 h-4" />
          </Link>
          <Link to="/login" className="btn-outline border-slate-600 text-slate-300 hover:bg-slate-800 text-base px-6 py-3">
            Sign in
          </Link>
        </div>
      </section>

      {/* Features */}
      <section className="max-w-6xl mx-auto px-6 pb-20">
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5">
          {features.map(({ icon: Icon, title, desc }) => (
            <div key={title} className="bg-white/5 border border-white/10 rounded-xl p-6 backdrop-blur-sm">
              <div className="w-10 h-10 bg-primary/20 rounded-lg flex items-center justify-center mb-4">
                <Icon className="w-5 h-5 text-blue-400" />
              </div>
              <h3 className="font-semibold text-white mb-2">{title}</h3>
              <p className="text-sm text-slate-400 leading-relaxed">{desc}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Supported conditions */}
      <section className="max-w-4xl mx-auto px-6 pb-24 text-center">
        <p className="text-xs font-semibold text-slate-500 uppercase tracking-wider mb-5">
          19 research categories · not a diagnostic tool
        </p>
        <div className="flex flex-wrap justify-center gap-2">
          {diseases.map(d => (
            <span key={d} className="px-3 py-1.5 bg-white/5 border border-white/10 rounded-full text-sm text-slate-300">
              {d}
            </span>
          ))}
          <span className="px-3 py-1.5 bg-white/5 border border-white/10 rounded-full text-sm text-slate-500">
            + 9 more
          </span>
        </div>

        {/* Disclaimer */}
        <div className="mt-12 bg-amber-900/20 border border-amber-700/40 rounded-xl p-5 text-left">
          <p className="text-xs text-amber-300 leading-relaxed">
            <strong>⚕ Medical Disclaimer:</strong> SkinHealth AI is an educational and research tool only.
            It does not provide medical diagnoses and is not a substitute for professional dermatological examination.
            Always consult a licensed healthcare professional for medical advice.
          </p>
        </div>
      </section>
    </div>
  )
}
