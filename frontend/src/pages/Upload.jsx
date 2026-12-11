import { useState, useRef, useCallback, useEffect } from 'react'
import { useNavigate } from 'react-router-dom'
import { predictImage, predictVideo, getEnvByLocation } from '../api/client'
import Navbar from '../components/Navbar'
import ImageCropper from '../components/ImageCropper'
import { Upload as UploadIcon, Image, Video, MapPin, X, CheckCircle, AlertCircle, Loader, Crop, RotateCcw, Pencil, ArrowRight, ChevronDown } from 'lucide-react'

const ACCEPTED_IMAGE = ['image/jpeg', 'image/png', 'image/webp', 'image/bmp']
const ACCEPTED_VIDEO = ['video/mp4', 'video/quicktime', 'video/x-msvideo']

export default function Upload() {
  const navigate  = useNavigate()
  const inputRef  = useRef()

  const [cropOpen, setCropOpen] = useState(false)
  const [originalFile, setOriginalFile] = useState(null)
  const [cropSelection, setCropSelection] = useState(null)
  const [notice, setNotice] = useState('')
  const [file,      setFile]      = useState(null)
  const [fileType,  setFileType]  = useState(null)
  const [preview,   setPreview]   = useState(null)
  const [dragging,  setDragging]  = useState(false)
  const [env,       setEnv]       = useState(null)
  const [progress,  setProgress]  = useState(0)
  const [loading,   setLoading]   = useState(false)
  const [error,     setError]     = useState('')
  const [locStatus, setLocStatus] = useState('idle') // idle | requesting | loading | done | denied

  useEffect(() => {
    if (!file) { setPreview(null); return }
    const url = URL.createObjectURL(file)
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  const requestLocation = () => {
    if (!navigator.geolocation) {
      setLocStatus('denied')
      return
    }
    setLocStatus('requesting')
    navigator.geolocation.getCurrentPosition(
      async (pos) => {
        setLocStatus('loading')
        try {
          const { data } = await getEnvByLocation(
            pos.coords.latitude,
            pos.coords.longitude
          )
          setEnv(data)
          setLocStatus('done')
        } catch {
          setLocStatus('error')
        }
      },
      () => setLocStatus('denied'),
      { timeout: 10000, maximumAge: 300000 }
    )
  }

  const handleFile = (f) => {
    if (!f) return
    setError('')
    const isImage = ACCEPTED_IMAGE.includes(f.type)
    const isVideo = ACCEPTED_VIDEO.includes(f.type)
    if (!isImage && !isVideo) {
      setError('Unsupported file type. Use JPG, PNG, WEBP, MP4, MOV, or AVI.')
      return
    }
    if (isImage && f.size > 10 * 1024 * 1024) {
      setError('Image must be under 10 MB.')
      return
    }
    if (isVideo && f.size > 500 * 1024 * 1024) {
      setError('Video must be under 500 MB.')
      return
    }
    setOriginalFile(f)
    setCropSelection(null)
    setNotice('')
    setFile(f)
    setFileType(isImage ? 'image' : 'video')
    setCropOpen(false)
  }

  const onDrop = useCallback((e) => {
    e.preventDefault()
    setDragging(false)
    handleFile(e.dataTransfer.files?.[0])
  }, [])

  const analyse = async () => {
    if (!file || cropOpen || loading) return
    setLoading(true)
    setError('')
    setProgress(0)
    const fd = new FormData()
    fd.append('file', file)
    try {
      let result
      if (fileType === 'image') {
        const { data } = await predictImage(fd, setProgress)
        result = data
      } else {
        const { data } = await predictVideo(fd, setProgress)
        result = data
      }
      navigate(`/result/${result.analysis_id}`, { state: { result } })
    } catch (err) {
      const msg =
        err.response?.data?.error ||
        err.response?.data?.detail ||
        'Analysis failed. Please try again.'
      setError(typeof msg === 'string' ? msg : JSON.stringify(msg))
    } finally {
      setLoading(false)
    }
  }

  // ── Location status UI ──────────────────────────────────────────
  const LocationStatus = () => {
    if (locStatus === 'idle' || locStatus === 'error') return (
      <div>
        <p className="text-sm text-muted mb-3">{locStatus === 'error' ? 'Weather could not be retrieved. You can retry or continue without it.' : 'Optional: view local weather separately from image analysis.'}</p>
        <button type="button" onClick={requestLocation} className="btn-outline">Use my location</button>
      </div>
    )

    if (locStatus === 'requesting') return (
      <div className="flex items-center gap-2 text-sm text-blue-700 bg-blue-50 border border-blue-200 rounded-lg px-4 py-3">
        <Loader className="w-4 h-4 animate-spin flex-shrink-0" />
        <span>Waiting for location permission…</span>
      </div>
    )

    if (locStatus === 'loading') return (
      <div className="flex items-center gap-2 text-sm text-blue-700 bg-blue-50 border border-blue-200 rounded-lg px-4 py-3">
        <Loader className="w-4 h-4 animate-spin flex-shrink-0" />
        <span>Fetching environmental data for your location…</span>
      </div>
    )

    if (locStatus === 'done' && env) return (
      <div className="space-y-3">
        <div className="flex items-center gap-2 text-sm text-green-700 bg-green-50 border border-green-200 rounded-lg px-4 py-3">
          <CheckCircle className="w-4 h-4 flex-shrink-0" />
          <div>
            <span className="font-medium">Location detected</span>
            {env.city && <span className="text-green-600"> — {env.city}</span>}
          </div>
        </div>

        {/* Environmental data cards */}
        <div className="grid grid-cols-3 gap-2">
          {[
            { label: 'Temperature', value: env.temperature != null ? `${env.temperature.toFixed(1)}°C` : '—' },
            { label: 'Humidity',    value: env.humidity    != null ? `${env.humidity.toFixed(0)}%`    : '—' },
            { label: 'UV Index',    value: env.uv_index    != null ? env.uv_index.toFixed(1)           : '—' },
            { label: 'AQI',         value: env.aqi         != null ? env.aqi                           : '—' },
            { label: 'PM2.5',       value: env.pm25        != null ? `${env.pm25.toFixed(0)} µg/m³`   : '—' },
            { label: 'Risk',        value: env.environment_risk?.toUpperCase() || '—' },
          ].map(({ label, value }) => (
            <div key={label} className="bg-slate-50 border border-slate-200 rounded-lg px-3 py-2 text-center">
              <p className="text-xs text-muted">{label}</p>
              <p className="text-sm font-semibold text-slate-800">{value}</p>
            </div>
          ))}
        </div>

        {env.most_influential_factor && (
          <p className="text-xs text-amber-700 bg-amber-50 border border-amber-200 rounded-lg px-3 py-2">
            ⚡ Most influential factor: <strong>{env.most_influential_factor}</strong>
          </p>
        )}
      </div>
    )

    if (locStatus === 'denied') return (
      <div className="space-y-3">
        <div className="flex items-start gap-2 text-sm text-amber-700 bg-amber-50 border border-amber-200 rounded-lg px-4 py-3">
          <AlertCircle className="w-4 h-4 flex-shrink-0 mt-0.5" />
          <div>
            <p className="font-medium">Location access denied</p>
            <p className="text-xs text-amber-600 mt-0.5">
              Local weather is unavailable. The image classifier does not use location or weather.
            </p>
          </div>
        </div>
        <button
          onClick={requestLocation}
          className="btn-outline w-full flex items-center justify-center gap-2 text-sm py-2.5">
          <MapPin className="w-4 h-4" />
          Try again — Allow location access
        </button>
      </div>
    )

    return null
  }

  function applyCrop(croppedFile, selection) {
    setFile(croppedFile)
    setCropSelection(selection)
    setCropOpen(false)
    setError('')
    setNotice('Crop applied. You can edit it again at any time before analysis.')
  }

  function restoreOriginal() {
    setFile(originalFile)
    setCropSelection(null)
    setCropOpen(false)
    setNotice('Original photo restored.')
  }

  function removeFile() {
    setFile(null)
    setOriginalFile(null)
    setFileType(null)
    setCropSelection(null)
    setCropOpen(false)
    setNotice('')
  }

  return (
    <div className="min-h-screen bg-surface">
      <Navbar />
      <main className="analysis-workspace max-w-5xl mx-auto px-4 sm:px-6 py-8 sm:py-10">
        <header className="mb-7">
          <p className="text-xs font-semibold tracking-widest uppercase text-primary mb-2">Your analysis workspace</p>
          <h1 className="text-3xl font-bold tracking-tight text-slate-900">Focus on the area that matters.</h1>
          <p className="text-muted text-sm mt-2">Choose a photo, adjust the area, and review the model’s output.</p>
        </header>

        <ol className="upload-steps" aria-label="Analysis steps">
          {[['Upload', !!file], ['Select area', !!cropSelection], ['Analyse', loading]].map(([label, done], i) =>
            <li key={label} className={done ? 'step-complete' : ''}><span>{done ? <CheckCircle className="w-4 h-4" /> : i + 1}</span>{label}{i === 1 && <small>optional</small>}</li>)}
        </ol>

        <input ref={inputRef} type="file" accept=".jpg,.jpeg,.png,.webp,.bmp,.mp4,.mov,.avi" className="hidden"
          onChange={e => { handleFile(e.target.files?.[0]); e.target.value = '' }} />

        <section className="upload-card mb-5">
          {cropOpen && originalFile ? (
            <ImageCropper key={originalFile.name + originalFile.lastModified} file={originalFile}
              initialSelection={cropSelection} onApply={applyCrop} onCancel={() => setCropOpen(false)} />
          ) : <>
            <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
              <h2 className="text-lg font-semibold text-slate-800">{file ? 'Review your upload' : 'Start with a clear photo'}</h2>
              {file && <span className="text-xs font-medium text-emerald-700 bg-emerald-50 rounded-full px-3 py-1">{cropSelection ? 'Custom crop ready' : 'Original selected'}</span>}
            </div>
            {!file ? (
              <button type="button" className={`drop-zone upload-drop ${dragging ? 'active' : ''}`}
                onDragOver={e => { e.preventDefault(); setDragging(true) }}
                onDragLeave={() => setDragging(false)} onDrop={onDrop} onClick={() => inputRef.current?.click()}>
                <span className="upload-icon"><UploadIcon className="w-7 h-7" /></span>
                <span className="block text-base font-semibold text-slate-800 mt-4">Drop your image here</span>
                <span className="block text-sm text-muted mt-1">or browse files from your device</span>
                <span className="block text-xs text-muted mt-4">JPG, PNG, WEBP, BMP · up to 10 MB<br />Video: MP4, MOV, AVI · up to 500 MB</span>
              </button>
            ) : <>
              <div className="upload-preview">
                {fileType === 'image' ? <img src={preview} alt={cropSelection ? 'Selected crop ready for analysis' : 'Original photo ready for analysis'} /> : <video src={preview} controls />}
              </div>
              <div className="flex items-center gap-3 pt-4">
                <span className="rounded-lg bg-blue-50 text-primary p-2">{fileType === 'image' ? <Image className="w-4 h-4" /> : <Video className="w-4 h-4" />}</span>
                <div className="min-w-0 flex-1"><p className="text-sm font-medium truncate">{file.name}</p><p className="text-xs text-muted">{(file.size / 1024 / 1024).toFixed(2)} MB{cropSelection ? ' · Original preserved' : ''}</p></div>
                <button type="button" disabled={loading} onClick={removeFile} className="editor-icon-button" aria-label="Remove selected file"><X className="w-4 h-4" /></button>
              </div>
              <div className="flex flex-wrap gap-2 mt-4 pt-4 border-t border-slate-100">
                {fileType === 'image' && <button type="button" disabled={loading} onClick={() => setCropOpen(true)} className="editor-secondary is-active">{cropSelection ? <Pencil className="w-4 h-4" /> : <Crop className="w-4 h-4" />}{cropSelection ? 'Edit crop' : 'Select area on image'}</button>}
                {cropSelection && <button type="button" disabled={loading} onClick={restoreOriginal} className="editor-secondary"><RotateCcw className="w-4 h-4" /> Restore original</button>}
                <button type="button" disabled={loading} onClick={() => inputRef.current?.click()} className="editor-secondary">Replace file</button>
              </div>
            </>}
          </>}
        </section>

        {notice && !cropOpen && <p role="status" className="flex items-center gap-2 text-sm text-emerald-800 mb-5"><CheckCircle className="w-4 h-4 flex-shrink-0" />{notice}</p>}

        <details className="weather-disclosure mb-5">
          <summary><span className="flex items-center gap-2"><MapPin className="w-4 h-4 text-slate-500" />Local conditions <span className="text-xs text-muted font-normal">Optional · separate from image analysis</span></span><ChevronDown className="w-4 h-4 flex-shrink-0" /></summary>
          <div className="px-5 pb-5"><LocationStatus /></div>
        </details>

        {error && <div role="alert" className="mb-4 p-4 bg-red-50 border border-red-200 rounded-xl text-sm text-red-700 flex items-start gap-2"><AlertCircle className="w-4 h-4 flex-shrink-0 mt-0.5" />{error}</div>}

        <div className="analysis-action-panel">
          <div><h2 className="text-sm font-semibold text-slate-800">{cropOpen ? 'Finish editing your image' : file ? 'Ready when you are' : 'Choose a file to continue'}</h2>
            <p className="text-xs text-muted mt-1">{cropOpen ? 'Apply your selection or cancel to keep the current photo.' : 'A crop selects the input area. It does not identify a lesion automatically.'}</p></div>
          <button onClick={analyse} disabled={!file || loading || cropOpen} className="btn-primary flex items-center justify-center gap-2 px-6 py-3 whitespace-nowrap">
            {loading ? <><span className="spinner" />{progress >= 100 ? 'Analysing…' : `Uploading ${progress}%`}</> : <>Analyse {fileType === 'video' ? 'video' : 'image'}<ArrowRight className="w-4 h-4" /></>}
          </button>
        </div>
        {loading && <div className="mt-3" role="status"><div className="h-1.5 bg-slate-200 rounded-full overflow-hidden"><div className={`h-full bg-primary rounded-full transition-all duration-300 ${progress >= 100 ? 'animate-pulse' : ''}`} style={{ width: `${Math.max(3, progress)}%` }} /></div><p className="text-xs text-muted mt-2">{progress >= 100 ? 'Upload complete. Preparing model outputs and explanations…' : 'Uploading your file…'}</p></div>}
        <p className="text-xs text-muted text-center mt-5">Research tool. Outputs may be incorrect and are not a medical diagnosis.</p>
      </main>
    </div>
  )
}
