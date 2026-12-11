import { useEffect, useState } from 'react'
import { getHistory } from '../api/client'
import Navbar from '../components/Navbar'
import HistoryTable from '../components/HistoryTable'
import AnalysisComparison from '../components/AnalysisComparison'
import { downloadText, buildHistoryCsv } from '../utils/reports'
import { ChevronLeft, ChevronRight } from 'lucide-react'

export default function History() {
  const [data,    setData]    = useState({ total: 0, items: [] })
  const [page,    setPage]    = useState(1)
  const [loading, setLoading] = useState(true)
  const [selected, setSelected] = useState([])
  const [error, setError] = useState('')
  const [query, setQuery] = useState('')
  const perPage = 10
  const items = data.items.filter(item => `${item.analysis_id} ${item.predicted_class || ''} ${item.journal?.tracking_label || ''}`.toLowerCase().includes(query.toLowerCase()))
  function toggle(id) { setSelected(ids => ids.includes(id) ? ids.filter(x => x !== id) : [...ids, id].slice(0, 2)) }
  function exportPage() {
    downloadText(`skin-health-history-page-${page}.csv`, buildHistoryCsv(items), 'text/csv')
  }

  useEffect(() => {
    setLoading(true)
    setError('')
    getHistory(page, perPage)
      .then(r => setData(r.data))
      .catch(() => setError('Could not load history. Please reload to retry.'))
      .finally(() => setLoading(false))
  }, [page])

  const totalPages = Math.ceil(data.total / perPage)

  return (
    <div className="min-h-screen bg-surface">
      <Navbar />
      <main className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
        <div className="flex items-center justify-between mb-6">
          <div>
            <h1 className="text-2xl font-bold text-slate-800">Analysis History</h1>
            <p className="text-muted text-sm mt-1">{data.total} total analyses</p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3 mb-5">
          <input aria-label="Filter this page by analysis number, model suggestion or tracking label" placeholder="Filter this page by condition, analysis number or area…" value={query} onChange={e => setQuery(e.target.value)} className="flex-1 min-w-64 border border-slate-300 rounded-xl px-4 py-2.5" />
          <button onClick={exportPage} disabled={!items.length || loading} className="btn-outline disabled:opacity-50">Export this page</button>
        </div>
        <p className="text-sm text-muted mb-4">Select two analyses to compare photos and saved observations. Selections are kept when you change pages.</p>
        {selected.length === 2 && <AnalysisComparison ids={selected} />}
        {error && <p role="alert" className="text-red-700 mb-4">{error}</p>}
        <div className="card">
          <HistoryTable items={items} loading={loading} selected={selected} onSelect={toggle} />

          {/* Pagination */}
          {totalPages > 1 && (
            <div className="flex items-center justify-between mt-5 pt-4 border-t border-border">
              <p className="text-sm text-muted">
                Page {page} of {totalPages}
              </p>
              <div className="flex gap-2">
                <button onClick={() => setPage(p => Math.max(1, p - 1))}
                  disabled={page === 1}
                  className="btn-outline flex items-center gap-1 text-sm px-3 py-1.5 disabled:opacity-40">
                  <ChevronLeft className="w-4 h-4" /> Previous
                </button>
                <button onClick={() => setPage(p => Math.min(totalPages, p + 1))}
                  disabled={page === totalPages}
                  className="btn-outline flex items-center gap-1 text-sm px-3 py-1.5 disabled:opacity-40">
                  Next <ChevronRight className="w-4 h-4" />
                </button>
              </div>
            </div>
          )}
        </div>
      </main>
    </div>
  )
}
