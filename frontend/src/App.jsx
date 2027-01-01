import { useState } from 'react'
import Home from './pages/Home.jsx'
import { hasAdminKey, setAdminKey } from './api.js'

// The dashboard reads the logs, so it needs the admin key. It is asked for here, kept in memory
// only (see src/api.js), and never stored: a reload asks again, which is the point.
function KeyPrompt({ onReady }) {
  const [key, setKey] = useState('')

  function submit(event) {
    event.preventDefault()
    if (!key.trim()) return
    setAdminKey(key)
    setKey('')
    onReady()
  }

  return (
    <div className="min-h-screen flex items-center justify-center bg-slate-950 px-4">
      <form onSubmit={submit} className="w-full max-w-sm space-y-4">
        <div>
          <h1 className="text-xl font-semibold text-white">ZeroInject dashboard</h1>
          <p className="mt-2 text-sm text-slate-400">
            Enter the admin API key. It is kept in this tab's memory only, never saved, and is
            asked for again after a reload.
          </p>
        </div>
        <input
          type="password"
          value={key}
          onChange={(event) => setKey(event.target.value)}
          autoComplete="off"
          placeholder="admin API key"
          aria-label="Admin API key"
          className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-white placeholder:text-slate-500 focus:outline-none focus:border-slate-500"
        />
        <button
          type="submit"
          disabled={!key.trim()}
          className="w-full rounded-lg bg-indigo-600 px-3 py-2 text-sm font-medium text-white disabled:opacity-50"
        >
          Open the dashboard
        </button>
      </form>
    </div>
  )
}

export default function App() {
  const [ready, setReady] = useState(hasAdminKey())
  return ready ? <Home /> : <KeyPrompt onReady={() => setReady(true)} />
}
