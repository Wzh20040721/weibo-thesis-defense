import axios from 'axios'

const api = axios.create({
  baseURL: '/api',
  timeout: 30000
})

// Request interceptor
api.interceptors.request.use(
  config => {
    return config
  },
  error => Promise.reject(error)
)

// Response interceptor
api.interceptors.response.use(
  response => response.data,
  error => {
    console.error('API Error:', error)
    return Promise.reject(error)
  }
)

// Config APIs
export const configApi = {
  list: () => api.get('/configs'),
  get: (name) => api.get(`/configs/${name}`),
  save: (data) => api.post('/configs', data),
  update: (name, data) => api.put(`/configs/${name}`, data),
  delete: (name) => api.delete(`/configs/${name}`)
}

// Run APIs (experiment runs)
export const runApi = {
  list: () => api.get('/runs'),
  get: (runId) => api.get(`/runs/${runId}/status`),
  start: (configName, runType = 'single', includeModels = []) =>
    api.post('/runs/start', {
      config_name: configName,
      run_type: runType,
      include_models: includeModels
    }),
  getStatus: (runId) => api.get(`/runs/${runId}/status`),
  getLogs: (runId, offset = 0) => api.get(`/runs/${runId}/logs`, { params: { offset } })
}

// Results APIs
export const resultsApi = {
  list: () => api.get('/results'),
  get: (path) => api.get(`/results/${path}`)
}

// Cache APIs
export const cacheApi = {
  list: () => api.get('/cache'),
  clear: () => api.delete('/cache')
}

// System APIs
export const systemApi = {
  health: () => api.get('/health')
}

// File APIs
export const fileApi = {
  openDirectory: (path) => api.post('/files/open-directory', { path })
}

export default api
