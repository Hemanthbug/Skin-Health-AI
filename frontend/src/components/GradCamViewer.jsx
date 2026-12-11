import { useState } from 'react'
import { Eye, Flame } from 'lucide-react'

export default function GradCamViewer({ originalUrl, overlayUrl, heatmapUrl, frameOverlays }) {
  const [tab, setTab] = useState('overlay')

  const hasImage  = originalUrl || overlayUrl
  const hasFrames = frameOverlays?.length > 0

  if (!hasImage && !hasFrames) return null

  return (
    <div className="card">
      <div className="flex items-center justify-between mb-4">
        <h3 className="section-title mb-0">Grad-CAM Visual Explanation</h3>
        <div className="flex items-center gap-1 bg-slate-100 rounded-lg p-1">
          {overlayUrl && (
            <button onClick={() => setTab('overlay')}
              className={`px-3 py-1 text-xs rounded-md font-medium transition-colors ${
                tab === 'overlay' ? 'bg-white shadow text-primary' : 'text-muted hover:text-slate-700'
              }`}>
              <span className="flex items-center gap-1"><Flame className="w-3 h-3" />Heatmap</span>
            </button>
          )}
          {originalUrl && (
            <button onClick={() => setTab('original')}
              className={`px-3 py-1 text-xs rounded-md font-medium transition-colors ${
                tab === 'original' ? 'bg-white shadow text-primary' : 'text-muted hover:text-slate-700'
              }`}>
              <span className="flex items-center gap-1"><Eye className="w-3 h-3" />Original</span>
            </button>
          )}
        </div>
      </div>

      <p className="text-xs text-muted mb-4">
        The heatmap highlights skin regions that most influenced the AI prediction.
        Red/yellow = high activation, blue = low activation.
      </p>

      {/* Single image */}
      {hasImage && (
        <div className="rounded-xl overflow-hidden border border-border bg-slate-50">
          <img
            src={tab === 'overlay' ? overlayUrl : originalUrl}
            alt={tab === 'overlay' ? 'Grad-CAM heatmap overlay' : 'Original image'}
            className="w-full object-contain max-h-80"
          />
        </div>
      )}

      {/* Video frames */}
      {hasFrames && (
        <div className="mt-4">
          <p className="text-xs font-semibold text-slate-500 uppercase tracking-wide mb-3">
            Key Frame Heatmaps
          </p>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            {frameOverlays.map((frame, i) => (
              <div key={i} className="rounded-lg overflow-hidden border border-border">
                <img src={frame.overlay_url || frame.frame_url}
                  alt={`Frame at ${frame.timestamp_sec}s`}
                  className="w-full object-cover aspect-square" />
                <div className="px-2 py-1.5 bg-slate-50">
                  <p className="text-xs text-muted">{frame.timestamp_sec}s</p>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
