import { HelpCircle } from 'lucide-react'

// Historical low/high labels and high class scores are not validated triage.
export default function RiskBadge({ size = 'md' }) {
  return <span className={`inline-flex items-center gap-1.5 rounded-full bg-amber-50 text-amber-900 border border-amber-200 font-medium ${size === 'lg' ? 'text-sm px-3 py-1.5' : 'text-xs px-2.5 py-1'}`}>
    <HelpCircle className="w-4 h-4 flex-shrink-0" />Clinician review needed
  </span>
}
