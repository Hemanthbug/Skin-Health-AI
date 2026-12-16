const STYLES = {
  patient:   'bg-slate-100 text-slate-700',
  clinician: 'bg-emerald-100 text-emerald-800',
  admin:     'bg-violet-100 text-violet-800',
}
const LABELS = { patient: 'Patient', clinician: 'Clinician', admin: 'Admin' }

export default function RoleBadge({ role = 'patient', className = '' }) {
  return <span className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-medium ${STYLES[role] || STYLES.patient} ${className}`}>
    {LABELS[role] || role}
  </span>
}
