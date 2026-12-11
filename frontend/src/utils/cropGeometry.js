// Coordinates are fractions of the original image, independent of display size.
export const clamp = (value, min = 0, max = 1) => Math.min(max, Math.max(min, value))
export const MIN_CROP = 0.025
export const DEFAULT_CROP = { x: 0.1, y: 0.1, width: 0.8, height: 0.8 }

export function drawCrop(start, end) {
  const x1 = clamp(start.x), y1 = clamp(start.y)
  const x2 = clamp(end.x), y2 = clamp(end.y)
  return { x: Math.min(x1, x2), y: Math.min(y1, y2), width: Math.abs(x2 - x1), height: Math.abs(y2 - y1) }
}

export function moveCrop(crop, dx, dy) {
  return { ...crop, x: clamp(crop.x + dx, 0, 1 - crop.width), y: clamp(crop.y + dy, 0, 1 - crop.height) }
}

export function resizeCrop(crop, handle, dx, dy) {
  let left = crop.x, top = crop.y, right = crop.x + crop.width, bottom = crop.y + crop.height
  if (handle.includes('w')) left = clamp(left + dx, 0, right - MIN_CROP)
  if (handle.includes('e')) right = clamp(right + dx, left + MIN_CROP, 1)
  if (handle.includes('n')) top = clamp(top + dy, 0, bottom - MIN_CROP)
  if (handle.includes('s')) bottom = clamp(bottom + dy, top + MIN_CROP, 1)
  return { x: left, y: top, width: right - left, height: bottom - top }
}

export function pixelCrop(crop, width, height) {
  const left = Math.min(width - 1, Math.round(clamp(crop.x) * width))
  const top = Math.min(height - 1, Math.round(clamp(crop.y) * height))
  const right = Math.max(left + 1, Math.min(width, Math.round((crop.x + crop.width) * width)))
  const bottom = Math.max(top + 1, Math.min(height, Math.round((crop.y + crop.height) * height)))
  return { x: left, y: top, width: right - left, height: bottom - top }
}

// Mirror Resize(256) + CenterCrop(224) so the preview doesn't promise that
// the classifier sees pixels outside its input. This does not change inference.
export function modelWindow(crop, imageWidth, imageHeight) {
  const pixels = pixelCrop(crop, imageWidth, imageHeight)
  const shortSide = Math.min(pixels.width, pixels.height)
  const width = Math.floor(pixels.width * 256 / shortSide)
  const height = Math.floor(pixels.height * 256 / shortSide)
  return { x: Math.round((width - 224) / 2) / width, y: Math.round((height - 224) / 2) / height, width: 224 / width, height: 224 / height }
}
