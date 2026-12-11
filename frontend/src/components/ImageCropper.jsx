import { useEffect, useRef, useState } from 'react'
import { Check, Crop, Maximize2, RotateCcw, X } from 'lucide-react'
import { DEFAULT_CROP, MIN_CROP, drawCrop, moveCrop, resizeCrop, pixelCrop, modelWindow, clamp } from '../utils/cropGeometry'

const HANDLES = [
  ['nw', 'Top left', 0, 0], ['n', 'Top', 50, 0], ['ne', 'Top right', 100, 0],
  ['w', 'Left', 0, 50], ['e', 'Right', 100, 50],
  ['sw', 'Bottom left', 0, 100], ['s', 'Bottom', 50, 100], ['se', 'Bottom right', 100, 100],
]
const placement = crop => ({ left: `${crop.x * 100}%`, top: `${crop.y * 100}%`, width: `${crop.width * 100}%`, height: `${crop.height * 100}%` })

export default function ImageCropper({ file, initialSelection, onApply, onCancel }) {
  const stage = useRef(null)
  const preview = useRef(null)
  const gesture = useRef(null)
  const alive = useRef(true)
  const [source, setSource] = useState(null)
  const [selection, setSelection] = useState(initialSelection || DEFAULT_CROP)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [drawMode, setDrawMode] = useState(!initialSelection)

  useEffect(() => {
    alive.current = true
    const url = URL.createObjectURL(file)
    const image = new window.Image()
    image.onload = () => { if (alive.current) setSource({ image, url }) }
    image.onerror = () => { if (alive.current) setError('This image could not be opened. Try another photo.') }
    image.src = url
    return () => { alive.current = false; URL.revokeObjectURL(url) }
  }, [file])

  const pixels = source ? pixelCrop(selection, source.image.naturalWidth, source.image.naturalHeight) : null
  const windowRect = source ? modelWindow(selection, source.image.naturalWidth, source.image.naturalHeight) : null
  const valid = selection.width >= MIN_CROP && selection.height >= MIN_CROP

  useEffect(() => {
    if (!source || !preview.current || !valid) return
    const crop = pixelCrop(selection, source.image.naturalWidth, source.image.naturalHeight)
    const window = modelWindow(selection, source.image.naturalWidth, source.image.naturalHeight)
    const context = preview.current.getContext('2d')
    context.drawImage(source.image, crop.x + crop.width * window.x, crop.y + crop.height * window.y,
      crop.width * window.width, crop.height * window.height, 0, 0, 224, 224)
  }, [source, selection, valid])

  function point(event) {
    const bounds = stage.current.getBoundingClientRect()
    return { x: clamp((event.clientX - bounds.left) / bounds.width), y: clamp((event.clientY - bounds.top) / bounds.height) }
  }
  function start(event, mode, handle = '') {
    if (!source || busy || (event.pointerType === 'mouse' && event.button !== 0) || gesture.current) return
    event.preventDefault()
    event.stopPropagation()
    const origin = point(event)
    gesture.current = { mode, handle, origin, crop: selection, pointerId: event.pointerId }
    stage.current.setPointerCapture(event.pointerId)
    setDragging(true)
    if (mode === 'draw') setSelection(drawCrop(origin, origin))
  }
  function nextSelection(current, next) {
    const dx = next.x - current.origin.x, dy = next.y - current.origin.y
    if (current.mode === 'draw') return drawCrop(current.origin, next)
    if (current.mode === 'move') return moveCrop(current.crop, dx, dy)
    return resizeCrop(current.crop, current.handle, dx, dy)
  }
  function drag(event) {
    const current = gesture.current
    if (!current || event.pointerId !== current.pointerId) return
    setSelection(nextSelection(current, point(event)))
  }
  function finish(event, cancelled = false) {
    const current = gesture.current
    if (!current || event.pointerId !== current.pointerId) return
    const finalCrop = cancelled ? current.crop : nextSelection(current, point(event))
    const usable = finalCrop.width >= MIN_CROP && finalCrop.height >= MIN_CROP
    setSelection(usable ? finalCrop : current.crop)
    gesture.current = null
    setDragging(false)
    if (!cancelled && usable) setDrawMode(false)
    if (stage.current.hasPointerCapture(event.pointerId)) stage.current.releasePointerCapture(event.pointerId)
  }
  function keyboard(event, handle) {
    if (busy) return
    const directions = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }
    const direction = directions[event.key]
    if (!direction) return
    event.preventDefault()
    event.stopPropagation()
    const step = event.shiftKey ? .025 : .005
    setSelection(crop => handle ? resizeCrop(crop, handle, direction[0] * step, direction[1] * step) : moveCrop(crop, direction[0] * step, direction[1] * step))
  }
  function apply() {
    if (!source || !valid || busy) return
    setBusy(true)
    setError('')
    try {
      const crop = pixelCrop(selection, source.image.naturalWidth, source.image.naturalHeight)
      const output = document.createElement('canvas')
      const scale = Math.min(1, 1600 / Math.max(crop.width, crop.height))
      output.width = Math.max(1, Math.round(crop.width * scale))
      output.height = Math.max(1, Math.round(crop.height * scale))
      output.getContext('2d').drawImage(source.image, crop.x, crop.y, crop.width, crop.height, 0, 0, output.width, output.height)
      output.toBlob(blob => {
        if (!alive.current) return
        setBusy(false)
        if (!blob) { setError('Could not save the crop. Please try again.'); return }
        const name = file.name.replace(/\.[^.]+$/, '') + '-crop.jpg'
        onApply(new File([blob], name, { type: 'image/jpeg' }), { ...selection })
      }, 'image/jpeg', .95)
    } catch { setBusy(false); setError('Could not prepare this image. Please try another photo.') }
  }

  return <section className="crop-editor" aria-label="Image crop editor" aria-busy={busy}>
    <div className="flex items-start justify-between gap-4 mb-5">
      <div><div className="flex items-center gap-2"><Crop className="w-5 h-5 text-primary" /><h2 className="text-lg font-semibold">Select the area</h2></div>
        <p id="crop-instructions" className="text-sm text-muted mt-1">Drag on the photo to draw a box. Move it or drag the handles to resize.</p></div>
      <button type="button" onClick={onCancel} disabled={busy} className="editor-icon-button" aria-label="Cancel crop editing"><X className="w-5 h-5" /></button>
    </div>
    <div className="grid lg:grid-cols-[minmax(0,1fr)_200px] gap-5">
      <div className="crop-workspace">
        {!source && <div role="status" className="p-16 text-sm text-muted">{error ? 'Image unavailable' : 'Opening photo…'}</div>}
        {source && <div ref={stage} className={`crop-stage ${dragging ? 'is-dragging' : ''} ${drawMode ? 'draw-mode' : ''}`} style={{ width: `min(100%, ${source.image.naturalWidth / source.image.naturalHeight * 460}px)` }}
          onPointerDown={e => start(e, 'draw')} onPointerMove={drag} onPointerUp={finish} onPointerCancel={e => finish(e, true)} onLostPointerCapture={e => finish(e, true)}>
          <img src={source.url} alt="Original photo. Draw a selection over the area you want to analyse." draggable={false} className="block w-full select-none" />
          <div role="group" aria-label="Selected area" aria-describedby="crop-instructions" tabIndex={0} className="crop-selection" style={placement(selection)} onPointerDown={e => start(e, drawMode ? 'draw' : 'move')} onKeyDown={e => keyboard(e)}>
            <span className="crop-grid-line vertical first" /><span className="crop-grid-line vertical second" />
            <span className="crop-grid-line horizontal first" /><span className="crop-grid-line horizontal second" />
            {windowRect && valid && <span className="crop-model-window" style={placement(windowRect)} />}
            {HANDLES.map(([handle, label, left, top]) => <button key={handle} type="button" className={`crop-handle handle-${handle}`} style={{ left: `${left}%`, top: `${top}%` }} aria-label={`Resize crop: ${label}`} disabled={busy}
              onPointerDown={e => start(e, 'resize', handle)} onKeyDown={e => keyboard(e, handle)} />)}
          </div>
        </div>}
      </div>
      <aside className="flex flex-col gap-3">
        <button type="button" disabled={!source || busy} aria-pressed={drawMode} className={`editor-secondary ${drawMode ? 'is-active' : ''}`} onClick={() => setDrawMode(v => !v)}><Crop className="w-4 h-4" />{drawMode ? 'Drag to draw a box' : 'Draw a new box'}</button>
        <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
          <p className="text-xs font-semibold text-slate-700 mb-2">Model input preview</p>
          <canvas ref={preview} width={224} height={224} className="w-full max-w-48 mx-auto rounded-lg bg-slate-200" aria-label="Approximate center crop the model will see" />
          <p className="text-xs text-muted mt-2">The dashed box shows the central area used by the model. Keep your area of interest inside it.</p>
        </div>
        <p className="text-xs text-muted" aria-live="polite">{pixels && valid ? `Selection: ${pixels.width} × ${pixels.height} pixels` : 'Draw a larger selection.'}</p>
        {pixels && Math.min(pixels.width, pixels.height) < 224 && <p className="text-xs text-amber-800">This is a small crop. A larger area may retain more detail.</p>}
        <button type="button" disabled={!source || busy} className="editor-secondary" onClick={() => setSelection({ x: 0, y: 0, width: 1, height: 1 })}><Maximize2 className="w-4 h-4" /> Select full image</button>
        <button type="button" disabled={!source || busy} className="editor-secondary" onClick={() => setSelection(initialSelection || DEFAULT_CROP)}><RotateCcw className="w-4 h-4" /> Reset selection</button>
        <p className="text-xs text-muted">Keyboard: focus the box or a handle, then use arrow keys. Hold Shift for larger steps.</p>
      </aside>
    </div>
    {error && <p role="alert" className="text-red-700 text-sm mt-4">{error}</p>}
    <div className="flex flex-wrap items-center justify-between gap-4 mt-5 pt-4 border-t border-slate-200">
      <p className="text-xs text-muted">Your original photo is kept. You can edit or remove the crop later.</p>
      <div className="flex gap-2"><button type="button" className="editor-secondary" onClick={onCancel} disabled={busy}>Cancel</button>
        <button type="button" disabled={!source || !valid || busy || dragging} onClick={apply} className="btn-primary flex items-center gap-2">{busy ? <span className="spinner" /> : <Check className="w-4 h-4" />}{busy ? 'Saving…' : 'Apply crop'}</button></div>
    </div>
  </section>
}
