// Every call to the Shield API from the dashboard goes through here.
//
// The admin key lives in this module variable and nowhere else: not in localStorage, not in a
// build-time constant, not in the URL. Closing the tab forgets it, and nothing on disk holds it.
import axios from 'axios'

const BASE = import.meta.env.VITE_API_URL || 'http://localhost:8000'

let adminKey = ''

export function setAdminKey(key) {
  adminKey = key.trim()
}

export function hasAdminKey() {
  return adminKey !== ''
}

const api = axios.create({ baseURL: BASE })

api.interceptors.request.use((config) => {
  if (adminKey) config.headers['X-API-Key'] = adminKey
  return config
})

export default api
