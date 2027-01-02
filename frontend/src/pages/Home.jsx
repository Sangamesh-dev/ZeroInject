import { useState } from 'react'
import Analyzer from '../components/Analyzer.jsx'
import Dashboard from '../components/Dashboard.jsx'
import ThreatLog from '../components/ThreatLog.jsx'
import MiddlewareTest from '../components/MiddlewareTest.jsx'

const TABS = ['Analyzer', 'Dashboard', 'Threat Log', 'Middleware Test']

export default function Home() {
  const [activeTab, setActiveTab] = useState(0)

  return (
    <div className="min-h-screen bg-bg font-sans">
      {/* Header */}
      <header className="border-b border-border px-6 py-4 flex items-center gap-3">
        {/* The real logo from docs/brand, used as it is: not redrawn, recoloured or stretched. */}
        <img
          src="/logo-on-dark.svg"
          alt="ZeroInject"
          width="196"
          height="40"
          className="h-10 w-auto"
        />
        <p className="text-slate-500 text-xs border-l border-border pl-3">
          Prompt Injection Defense Middleware
        </p>
      </header>

      {/* Tab Nav */}
      <nav className="border-b border-border px-6 flex gap-1">
        {TABS.map((tab, i) => (
          <button
            key={tab}
            onClick={() => setActiveTab(i)}
            className={`px-4 py-3 text-sm font-medium transition-colors border-b-2 -mb-px ${
              activeTab === i
                ? 'border-accent text-accent'
                : 'border-transparent text-slate-400 hover:text-slate-200'
            }`}
          >
            {tab}
          </button>
        ))}
      </nav>

      {/* Content */}
      <main className="p-6 max-w-7xl mx-auto">
        {activeTab === 0 && <Analyzer />}
        {activeTab === 1 && <Dashboard />}
        {activeTab === 2 && <ThreatLog />}
        {activeTab === 3 && <MiddlewareTest />}
      </main>
    </div>
  )
}
