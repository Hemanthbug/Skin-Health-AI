/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      colors: {
        primary:  { DEFAULT: '#2563eb', dark: '#1d4ed8', light: '#3b82f6' },
        success:  '#10b981',
        warning:  '#f59e0b',
        danger:   '#ef4444',
        surface:  '#f8fafc',
        card:     '#ffffff',
        border:   '#e2e8f0',
        muted:    '#64748b',
      },
      fontFamily: { sans: ['Inter', 'system-ui', 'sans-serif'] },
      boxShadow: {
        card: '0 1px 3px rgba(0,0,0,.08), 0 1px 2px rgba(0,0,0,.06)',
        lift: '0 4px 12px rgba(0,0,0,.12)',
      },
    },
  },
  plugins: [],
}
