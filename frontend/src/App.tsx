import { useEffect, useState } from 'react'
import {
  Activity,
  Fingerprint,
  KeyRound,
  LayoutDashboard,
  Radio,
  Shield,
  ShieldCheck,
  UserCheck,
} from 'lucide-react'
import { LiveCallGuard } from './components/LiveCallGuard'
import { FirewallAndIncidents } from './components/FirewallAndIncidents'
import { WatermarkStudio } from './components/WatermarkStudio'

type View = 'overview' | 'live' | 'firewall' | 'watermark' | 'apikeys'

export default function App() {
  const [view, setView] = useState<View>('overview')
  const [usage, setUsage] = useState<any>(null)
  const [compliance, setCompliance] = useState<any>(null)
  const [keys, setKeys] = useState<any[]>([])
  const [newKeyName, setNewKeyName] = useState('Production Voice API')
  const [mintedToken, setMintedToken] = useState<string | null>(null)

  async function refreshTelemetry() {
    try {
      const [u, c, k] = await Promise.all([
        fetch('/v1/usage').then((r) => r.json()),
        fetch('/v1/compliance/eu-ai-act').then((r) => r.json()),
        fetch('/v1/api-keys').then((r) => r.json()),
      ])
      setUsage(u)
      setCompliance(c)
      setKeys(k)
    } catch {}
  }

  useEffect(() => {
    refreshTelemetry()
  }, [])

  async function mintKey() {
    const res = await fetch(`/v1/api-keys?name=${encodeURIComponent(newKeyName)}&plan=growth`, { method: 'POST' })
    const data = await res.json()
    setMintedToken(data.token)
    await refreshTelemetry()
  }

  async function revokeKey(id: string) {
    await fetch(`/v1/api-keys/${id}`, { method: 'DELETE' })
    await refreshTelemetry()
  }

  const navItems: Array<{ id: View; label: string; icon: any }> = [
    { id: 'overview', label: 'Overview & Compliance', icon: LayoutDashboard },
    { id: 'live', label: 'Live Call Guard (WS)', icon: Radio },
    { id: 'firewall', label: 'Voice Firewall & SOC', icon: Shield },
    { id: 'watermark', label: 'Watermark Studio', icon: Fingerprint },
    { id: 'apikeys', label: 'API Keys & SDK', icon: KeyRound },
  ]

  return (
    <div className="flex min-h-screen">
      {/* Sidebar */}
      <aside className="hidden w-64 flex-col border-r border-slate-800/80 bg-[#070b14]/90 p-5 md:flex">
        <div className="mb-8 flex items-center gap-2.5 text-lg font-extrabold tracking-tight">
          <span className="h-2.5 w-2.5 rounded-full bg-cyan-400 shadow-[0_0_12px_#22d3ee]" />
          TraceMark
          <span className="rounded-md bg-indigo-500/15 px-1.5 py-0.5 font-mono text-[10px] text-indigo-300">v1.0</span>
        </div>
        <nav className="flex-1 space-y-1">
          {navItems.map((item) => {
            const Icon = item.icon
            const active = view === item.id
            return (
              <button
                key={item.id}
                onClick={() => setView(item.id)}
                className={`flex w-full items-center gap-3 rounded-xl px-3.5 py-2.5 text-sm font-medium transition ${
                  active
                    ? 'bg-indigo-500/15 text-white border border-indigo-500/30'
                    : 'text-slate-400 hover:bg-slate-800/60 hover:text-slate-200'
                }`}
              >
                <Icon className={`h-4 w-4 ${active ? 'text-cyan-400' : 'text-slate-500'}`} />
                {item.label}
              </button>
            )
          })}
        </nav>
        <div className="mt-6 rounded-xl border border-slate-800 bg-panel p-3.5 text-xs">
          <div className="flex items-center gap-2 font-semibold text-emerald-400">
            <ShieldCheck className="h-4 w-4" /> Deepfake AI Active
          </div>
          <div className="mt-1 truncate font-mono text-[11px] text-slate-400">
            {usage?.deepfake_model_id || 'Connecting...'}
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 overflow-y-auto p-6 lg:p-10">
        {view === 'overview' && (
          <div className="space-y-8">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div>
                <h1 className="text-3xl font-extrabold tracking-tight">Voice AI Trust &amp; Security Platform</h1>
                <p className="mt-1 text-sm text-slate-400">
                  Cryptographic Ed25519 audio provenance, trained WavLM deepfake detection, and real-time Voice Firewall.
                </p>
              </div>
              <button
                onClick={() => setView('live')}
                className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-indigo-500 to-cyan-500 px-4 py-2.5 text-sm font-semibold text-white shadow-lg shadow-indigo-500/20"
              >
                <Radio className="h-4 w-4" /> Launch Live Call Guard
              </button>
            </div>

            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <div className="rounded-2xl border border-slate-800 bg-panel/90 p-5">
                <div className="text-xs uppercase tracking-wider text-slate-400">Signed Assets</div>
                <div className="mt-2 text-3xl font-extrabold">{usage?.stats?.assets ?? '—'}</div>
              </div>
              <div className="rounded-2xl border border-slate-800 bg-panel/90 p-5">
                <div className="text-xs uppercase tracking-wider text-slate-400">Registered Issuers</div>
                <div className="mt-2 text-3xl font-extrabold">{usage?.stats?.issuers ?? '—'}</div>
              </div>
              <div className="rounded-2xl border border-slate-800 bg-panel/90 p-5">
                <div className="text-xs uppercase tracking-wider text-slate-400">Active API Keys</div>
                <div className="mt-2 text-3xl font-extrabold text-cyan-400">{usage?.active_api_keys ?? '—'}</div>
              </div>
              <div className="rounded-2xl border border-slate-800 bg-panel/90 p-5">
                <div className="text-xs uppercase tracking-wider text-slate-400">Metered API Calls</div>
                <div className="mt-2 text-3xl font-extrabold text-emerald-400">{usage?.metered_api_requests ?? '—'}</div>
              </div>
            </div>

            <div className="grid gap-6 lg:grid-cols-2">
              <div className="rounded-2xl border border-slate-800 bg-panel/90 p-6 space-y-3">
                <h3 className="flex items-center gap-2 text-base font-semibold">
                  <Activity className="h-4 w-4 text-cyan-400" /> EU AI Act Article 50 Compliance
                </h3>
                <p className="text-xs text-slate-400">{compliance?.regulation || 'Loading compliance status...'}</p>
                <div className="space-y-2 font-mono text-xs text-slate-300">
                  <div>✓ Watermark Engine: {compliance?.controls?.imperceptible_watermarking?.engine || '—'}</div>
                  <div>✓ Cryptographic Standard: Ed25519 + Instant Key Revocation</div>
                  <div>
                    ✓ Passive Deepfake AI:{' '}
                    {compliance?.controls?.passive_deepfake_detection?.enabled ? 'ACTIVE (Temporal Localization)' : 'Not Configured'}
                  </div>
                  <div>✓ Append-Only Audit Events: {compliance?.controls?.audit_trail?.append_only_events ?? 0}</div>
                </div>
              </div>

              <div className="rounded-2xl border border-slate-800 bg-panel/90 p-6 space-y-3">
                <h3 className="flex items-center gap-2 text-base font-semibold">
                  <UserCheck className="h-4 w-4 text-indigo-400" /> Ecosystem Quick Actions
                </h3>
                <div className="grid gap-2.5 sm:grid-cols-2">
                  <button onClick={() => setView('firewall')} className="rounded-xl border border-slate-700 bg-panel2 p-3 text-left text-xs hover:border-indigo-500">
                    <div className="font-semibold text-slate-100">Voice Firewall</div>
                    <div className="text-slate-400">Evaluate calls &amp; triage incidents</div>
                  </button>
                  <button onClick={() => setView('watermark')} className="rounded-xl border border-slate-700 bg-panel2 p-3 text-left text-xs hover:border-indigo-500">
                    <div className="font-semibold text-slate-100">Watermark Studio</div>
                    <div className="text-slate-400">Sign, attack &amp; export PDF certs</div>
                  </button>
                  <button onClick={() => setView('live')} className="rounded-xl border border-slate-700 bg-panel2 p-3 text-left text-xs hover:border-indigo-500">
                    <div className="font-semibold text-slate-100">Live Call Guard</div>
                    <div className="text-slate-400">Real-time WebSocket mic monitor</div>
                  </button>
                  <button onClick={() => setView('apikeys')} className="rounded-xl border border-slate-700 bg-panel2 p-3 text-left text-xs hover:border-indigo-500">
                    <div className="font-semibold text-slate-100">API Keys &amp; SDK</div>
                    <div className="text-slate-400">Mint persisted tm_live_ keys</div>
                  </button>
                </div>
              </div>
            </div>
          </div>
        )}

        {view === 'live' && <LiveCallGuard />}
        {view === 'firewall' && <FirewallAndIncidents />}
        {view === 'watermark' && <WatermarkStudio />}

        {view === 'apikeys' && (
          <div className="space-y-6">
            <div>
              <h2 className="text-2xl font-bold tracking-tight">Customer API Keys &amp; Developer SDK</h2>
              <p className="text-sm text-slate-400">SQLite-persisted SHA-256 hashed keys with atomic request metering.</p>
            </div>
            <div className="grid gap-6 lg:grid-cols-2">
              <div className="rounded-2xl border border-slate-800 bg-panel/90 p-6 space-y-4">
                <h3 className="font-semibold">Mint New API Key</h3>
                <input
                  value={newKeyName}
                  onChange={(e) => setNewKeyName(e.target.value)}
                  className="w-full rounded-xl border border-slate-700 bg-panel2 px-3 py-2 text-sm text-slate-100"
                />
                <button onClick={mintKey} className="rounded-xl bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-500">
                  Generate tm_live_ Key
                </button>
                {mintedToken && (
                  <div className="rounded-xl border border-emerald-500/40 bg-emerald-500/10 p-3 font-mono text-xs text-emerald-300 break-all">
                    <div className="mb-1 font-bold">COPY NOW (SHOWN ONCE):</div>
                    {mintedToken}
                  </div>
                )}
              </div>
              <div className="rounded-2xl border border-slate-800 bg-panel/90 p-6">
                <h3 className="mb-3 font-semibold">Active &amp; Revoked Keys</h3>
                <div className="space-y-2 text-xs">
                  {keys.map((k) => (
                    <div key={k.key_id} className="flex items-center justify-between rounded-xl border border-slate-800 bg-panel2 px-3 py-2.5">
                      <div>
                        <div className="font-semibold text-slate-200">{k.name}</div>
                        <div className="font-mono text-slate-400">
                          {k.prefix} · {k.requests_count} reqs · {k.status}
                        </div>
                      </div>
                      {k.status === 'active' && (
                        <button onClick={() => revokeKey(k.key_id)} className="rounded-lg bg-red-500/15 px-2.5 py-1 text-red-300 hover:bg-red-500/25">
                          Revoke
                        </button>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  )
}
