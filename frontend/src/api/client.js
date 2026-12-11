import axios from 'axios'

const client = axios.create({
  baseURL: '/api',
  timeout: 120000, // 2 min for video uploads
})

// Attach JWT token to every request
client.interceptors.request.use((config) => {
  const token = localStorage.getItem('token')
  if (token) config.headers.Authorization = `Bearer ${token}`
  return config
})

// On 401 → clear token and redirect to login
client.interceptors.response.use(
  (res) => res,
  (err) => {
    if (err.response?.status === 401) {
      localStorage.removeItem('token')
      localStorage.removeItem('user')
      window.location.href = '/login'
    }
    return Promise.reject(err)
  }
)

// ── Auth ──────────────────────────────────────────────────────────────────────
export const signup = (data) => client.post('/auth/signup', data)
export const login  = (data) => client.post('/auth/login',  data)
export const getMe  = ()     => client.get('/auth/me')

// ── Prediction ────────────────────────────────────────────────────────────────
export const predictImage = (formData, onProgress) =>
  client.post('/predict/image', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
    onUploadProgress: (e) => onProgress?.(Math.round((e.loaded / e.total) * 100)),
  })

export const predictVideo = (formData, onProgress) =>
  client.post('/predict/video', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
    onUploadProgress: (e) => onProgress?.(Math.round((e.loaded / e.total) * 100)),
    timeout: 300000, // 5 min for video
  })

// ── Environment ───────────────────────────────────────────────────────────────
export const getEnvByLocation = (lat, lon)       => client.post('/environment/by-location', { latitude: lat, longitude: lon })
export const getEnvByCity     = (city)           => client.post('/environment/by-city',     { city })
export const getEnvByZip      = (zip, country)   => client.post('/environment/by-zip',      { zip_code: zip, country_code: country || 'US' })
export const getEnvCurrent    = ()               => client.get('/environment/current')

// ── History ───────────────────────────────────────────────────────────────────
export const getHistory    = (page = 1, perPage = 10) => client.get(`/history?page=${page}&per_page=${perPage}`)
export const getAnalysis   = (id)                     => client.get(`/history/${id}`)

// ── Knowledge ─────────────────────────────────────────────────────────────────
export const getKBStatus   = ()    => client.get('/knowledge/status')
export const getDiseases   = ()    => client.get('/knowledge/diseases')
export const getDisease    = (cls) => client.get(`/knowledge/disease/${encodeURIComponent(cls)}`)

export default client

export const regenerateGradcam = (id) => client.post(`/explain/gradcam/${id}`)
export const saveJournal = (id, data) => client.put(`/history/${id}/journal`, data)
