import { useNavigate } from 'react-router-dom'
import { Eye, Image, Video } from 'lucide-react'

export default function HistoryTable({ items = [], loading, selected = [], onSelect }) {
  const navigate = useNavigate()

  if (loading) return (
    <div className="animate-pulse space-y-2">
      {[1,2,3].map(i => <div key={i} className="h-14 bg-slate-100 rounded-lg" />)}
    </div>
  )

  if (!items.length) return (
    <div className="text-center py-10 text-muted text-sm">
      No analyses yet — upload a skin image to get started.
    </div>
  )

  return (
    <div className="overflow-x-auto rounded-xl border border-border">
      <table className="w-full text-sm">
        <thead>
          <tr className="bg-slate-50 border-b border-border text-xs font-semibold text-slate-500 uppercase tracking-wide">
            <th className="px-4 py-3 text-left">Compare</th>
            <th className="px-4 py-3 text-left">#</th>
            <th className="px-4 py-3 text-left">Type</th>
            <th className="px-4 py-3 text-left">Tracking label</th>
            <th className="px-4 py-3 text-left">Model suggestion (unconfirmed)</th>
            <th className="px-4 py-3 text-left">Date</th>
            <th className="px-4 py-3 text-left">Action</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-100">
          {items.map(item => (
            <tr key={item.analysis_id}
              className="hover:bg-slate-50 transition-colors cursor-pointer"
              onClick={() => navigate(`/result/${item.analysis_id}`)}>
              <td className="px-4 py-3" onClick={e => e.stopPropagation()}><input type="checkbox" aria-label={`Compare analysis ${item.analysis_id}`} checked={selected.includes(item.analysis_id)} disabled={!selected.includes(item.analysis_id) && selected.length >= 2} onChange={() => onSelect?.(item.analysis_id)} /></td>
              <td className="px-4 py-3 text-muted">{item.analysis_id}</td>
              <td className="px-4 py-3">
                {item.input_type === 'video'
                  ? <span className="flex items-center gap-1 text-indigo-600"><Video className="w-3.5 h-3.5" />Video</span>
                  : <span className="flex items-center gap-1 text-primary"><Image className="w-3.5 h-3.5" />Image</span>}
              </td>
              <td className="px-4 py-3 font-medium text-slate-800 max-w-48 truncate">
                {item.journal?.tracking_label || 'Unlabelled observation'}
              </td>
              <td className="px-4 py-3">{item.predicted_class?.replaceAll('_', ' ') || 'Unavailable'}</td>
              <td className="px-4 py-3 text-muted whitespace-nowrap">
                {new Date(item.created_at).toLocaleDateString('en-US', {
                  month: 'short', day: 'numeric', year: 'numeric'
                })}
              </td>
              <td className="px-4 py-3">
                <button className="flex items-center gap-1 text-primary hover:underline text-xs font-medium">
                  <Eye className="w-3.5 h-3.5" /> View
                </button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
