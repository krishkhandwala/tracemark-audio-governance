import { useEffect, useState } from 'react'
import { AlertTriangle, CheckCircle2, Flame, Shield, Upload } from 'lucide-react'
import { generateDemoWav } from '../lib/audio'

export function FirewallAndIncidents() {
  const [policy, setPolicy] = useState('call_center_fraud')
  const [file, setFile] = useState<File | null>(null)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState<any>(null)
  const [incidents, setIncidents] = useState<any[]>([])

  async function loadIncidents() {
    try {
      const r = await fetch('/v1/incidents')
      if (r.ok) setIncidents(await r.json())
    } catch {}
  }

  useEffect(() => {
    loadIncidents()
  }, [])

  async function runEvaluate() {
    setLoading(true)
    try {
      const blob = file || generateDemoWav(3, 16000)
      const fd = new FormData()
      fd.append('policy_id', policy)
      fd.append('audio', blob, file ? file.name : 'demo_call.wav')
      const res = await fetch('/v1/firewall/evaluate', { method: 'POST', body: fd })
      const data = await res.json()
      setResult(data)
      await loadIncidents()
    } finally {
      setLoading(false)
    }
  }

  async function resolveIncident(id: string) {
    await fetch(`/v1/incidents/${id}?status=resolved`, { method: 'PATCH' })
    await loadIncidents()
  }

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold tracking-tight">Voice Firewall &amp; Incident Triage</h2>
        <p className="text-sm text-slate-400">
          Multi-layer policy enforcement combining Ed25519 Watermark, Trained WavLM Deepfake, Temporal Splice, Voiceprint &amp; Signal Forensics.
        </p>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <div className="rounded-2xl border border-slate-800 bg-panel/90 p-6 space-y-4">
          <h3 className="flex items-center gap-2 text-base font-semibold">
            <Shield className="h-4 w-4 text-indigo-400" /> Evaluate Incoming Audio
          </h3>
          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-400">Security Policy</label>
            <select
              value={policy}
              onChange={(e) => setPolicy(e.target.value)}
              className="w-full rounded-xl border border-slate-700 bg-panel2 px-3 py-2.5 text-sm text-slate-100"
            >
              <option value="fintech_kyc">Fintech &amp; Banking Voice KYC (Strict)</option>
              <option value="call_center_fraud">Call Center Fraud Shield</option>
              <option value="eu_ai_act_strict">EU AI Act Article 50 Publishing Gate</option>
              <option value="media_moderation">Social &amp; Media Trust &amp; Safety</option>
            </select>
          </div>
          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-400">Audio File (WAV / MP3 / M4A / OGG — or leave blank for demo clip)</label>
            <input
              type="file"
              accept="audio/*"
              onChange={(e) => setFile(e.target.files?.[0] || null)}
              className="w-full rounded-xl border border-slate-700 bg-panel2 px-3 py-2 text-sm text-slate-300"
            />
          </div>
          <button
            onClick={runEvaluate}
            disabled={loading}
            className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-indigo-500 to-violet-600 px-4 py-2.5 text-sm font-semibold text-white hover:opacity-95 disabled:opacity-50"
          >
            <Upload className="h-4 w-4" /> {loading ? 'Evaluating Firewall...' : 'Run Voice Firewall Evaluation'}
          </button>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-panel/90 p-6">
          <h3 className="mb-3 text-base font-semibold">Enforcement Verdict</h3>
          {!result ? (
            <p className="text-sm text-slate-500">Run an evaluation to inspect the real-time risk score, temporal timeline, and triggered rules.</p>
          ) : (
            <div className="space-y-4">
              <div className="flex items-center justify-between rounded-xl border border-slate-700 bg-panel2 p-4">
                <div>
                  <div className="text-xs uppercase tracking-wider text-slate-400">Decision</div>
                  <div
                    className={`text-2xl font-extrabold ${
                      result.decision.action === 'ALLOW'
                        ? 'text-emerald-400'
                        : result.decision.action === 'BLOCK'
                        ? 'text-red-400'
                        : 'text-amber-400'
                    }`}
                  >
                    {result.decision.action}
                  </div>
                </div>
                <div className="text-right">
                  <div className="text-xs uppercase tracking-wider text-slate-400">Risk Score</div>
                  <div className="font-mono text-2xl font-bold">{result.decision.risk_score}/100</div>
                </div>
              </div>
              <div className="space-y-1.5 text-xs">
                <div className="font-semibold text-slate-300">Triggered Rules</div>
                {result.decision.triggered_rules.length === 0 ? (
                  <div className="text-emerald-400">✓ All security controls passed</div>
                ) : (
                  result.decision.triggered_rules.map((r: string, i: number) => (
                    <div key={i} className="rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-1.5 font-mono text-red-300">
                      {r}
                    </div>
                  ))
                )}
              </div>
              {result.deepfake?.timeline?.length > 0 && (
                <div className="space-y-1.5">
                  <div className="text-xs font-semibold text-slate-300">Temporal Deepfake Localization (2s Windows)</div>
                  {result.deepfake.timeline.map((seg: any, idx: number) => {
                    const pct = Math.round(seg.spoof_probability * 100)
                    return (
                      <div key={idx} className="grid grid-cols-[88px_1fr_42px] items-center gap-2 font-mono text-xs">
                        <span className="text-slate-400">
                          {seg.start_sec.toFixed(1)}s–{seg.end_sec.toFixed(1)}s
                        </span>
                        <div className="h-2 overflow-hidden rounded-full bg-slate-800">
                          <div
                            className={`h-full ${pct >= 60 ? 'bg-red-500' : pct <= 40 ? 'bg-emerald-500' : 'bg-amber-400'}`}
                            style={{ width: `${pct}%` }}
                          />
                        </div>
                        <span className="text-right text-slate-300">{pct}%</span>
                      </div>
                    )
                  })}
                </div>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Persisted Incident Triage Queue */}
      <div className="rounded-2xl border border-slate-800 bg-panel/90 p-6">
        <div className="mb-4 flex items-center justify-between">
          <h3 className="flex items-center gap-2 text-base font-semibold">
            <Flame className="h-4 w-4 text-amber-400" /> Persisted Security Incident Queue (SQLite)
          </h3>
          <button onClick={loadIncidents} className="rounded-lg border border-slate-700 px-3 py-1 text-xs text-slate-300 hover:bg-slate-800">
            Refresh
          </button>
        </div>
        {incidents.length === 0 ? (
          <p className="text-sm text-slate-500">No blocked or quarantined incidents yet.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-2 pr-4">Incident ID</th>
                  <th className="py-2 pr-4">Title</th>
                  <th className="py-2 pr-4">Severity</th>
                  <th className="py-2 pr-4">Risk</th>
                  <th className="py-2 pr-4">Status</th>
                  <th className="py-2">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {incidents.map((inc) => (
                  <tr key={inc.incident_id}>
                    <td className="py-2.5 pr-4 font-mono text-cyan-400">{inc.incident_id}</td>
                    <td className="py-2.5 pr-4 text-slate-200">{inc.title}</td>
                    <td className="py-2.5 pr-4 font-mono uppercase text-red-400">{inc.severity}</td>
                    <td className="py-2.5 pr-4 font-mono">{inc.risk_score}/100</td>
                    <td className="py-2.5 pr-4">
                      <span className="inline-flex items-center gap-1 rounded-full bg-slate-800 px-2.5 py-0.5 font-mono text-[11px]">
                        {inc.status === 'resolved' ? (
                          <CheckCircle2 className="h-3 w-3 text-emerald-400" />
                        ) : (
                          <AlertTriangle className="h-3 w-3 text-amber-400" />
                        )}
                        {inc.status}
                      </span>
                    </td>
                    <td className="py-2.5">
                      {inc.status === 'open' && (
                        <button
                          onClick={() => resolveIncident(inc.incident_id)}
                          className="rounded-lg bg-emerald-500/15 px-2.5 py-1 text-xs font-medium text-emerald-300 hover:bg-emerald-500/25"
                        >
                          Resolve
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  )
}
