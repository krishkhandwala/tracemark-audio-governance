import { useState } from 'react'
import { ExternalLink, Fingerprint, ShieldCheck, Zap } from 'lucide-react'
import { generateDemoWav } from '../lib/audio'

export function WatermarkStudio() {
  const [file, setFile] = useState<File | null>(null)
  const [attack, setAttack] = useState('noise')
  const [markedBlob, setMarkedBlob] = useState<Blob | null>(null)
  const [attackedBlob, setAttackedBlob] = useState<Blob | null>(null)
  const [embedRes, setEmbedRes] = useState<any>(null)
  const [verifyRes, setVerifyRes] = useState<any>(null)
  const [busy, setBusy] = useState('')

  async function ensureIssuer(): Promise<string> {
    const list = await (await fetch('/v1/issuers')).json()
    const active = list.find((i: any) => i.status === 'active')
    if (active) return active.issuer_id
    const created = await (
      await fetch('/v1/issuers', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: 'TraceMark Studio', organization: 'TraceMark Enterprise' }),
      })
    ).json()
    return created.issuer_id
  }

  async function runEmbed() {
    setBusy('embed')
    try {
      const iid = await ensureIssuer()
      const audioBlob = file || generateDemoWav(3, 16000)
      const fd = new FormData()
      fd.append('issuer_id', iid)
      fd.append('audio', audioBlob, file ? file.name : 'studio_demo.wav')
      const res = await (await fetch('/v1/watermarks', { method: 'POST', body: fd })).json()
      setEmbedRes(res)
      const dl = await (await fetch(`/v1/assets/${res.asset_id}/audio`)).blob()
      setMarkedBlob(dl)
      setAttackedBlob(null)
      setVerifyRes(null)
    } finally {
      setBusy('')
    }
  }

  async function runAttack() {
    if (!markedBlob) return
    setBusy('attack')
    try {
      const fd = new FormData()
      fd.append('attack', attack)
      fd.append('audio', markedBlob, 'marked.wav')
      const res = await fetch('/v1/playground/attack', { method: 'POST', body: fd })
      setAttackedBlob(await res.blob())
    } finally {
      setBusy('')
    }
  }

  async function runVerify() {
    const target = attackedBlob || markedBlob
    if (!target) return
    setBusy('verify')
    try {
      const fd = new FormData()
      fd.append('audio', target, 'probe.wav')
      setVerifyRes(await (await fetch('/v1/verify', { method: 'POST', body: fd })).json())
    } finally {
      setBusy('')
    }
  }

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold tracking-tight">Cryptographic Watermark Studio</h2>
        <p className="text-sm text-slate-400">
          Embed 128-bit opaque locators, bind Ed25519 provenance signatures, test real-world channel attacks, and export PDF certificates.
        </p>
      </div>

      <div className="grid gap-5 lg:grid-cols-3">
        {/* Step 1 */}
        <div className="flex flex-col justify-between rounded-2xl border border-slate-800 bg-panel/90 p-5 space-y-4">
          <div className="space-y-3">
            <div className="font-mono text-xs uppercase text-cyan-400">Step 1 · Sign &amp; Embed</div>
            <h3 className="font-semibold">Watermark Audio</h3>
            <input
              type="file"
              accept="audio/*"
              onChange={(e) => setFile(e.target.files?.[0] || null)}
              className="w-full rounded-xl border border-slate-700 bg-panel2 px-3 py-2 text-xs text-slate-300"
            />
            <button
              onClick={runEmbed}
              disabled={busy !== ''}
              className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
            >
              <Fingerprint className="h-4 w-4" /> {busy === 'embed' ? 'Signing...' : '1. Watermark & Sign'}
            </button>
          </div>
          {embedRes && (
            <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-3 font-mono text-xs text-emerald-300">
              <div>✓ Asset: {embedRes.asset_id}</div>
              <div>✓ Key: {embedRes.key_id}</div>
              <a
                href={`/v1/assets/${embedRes.asset_id}/certificate`}
                target="_blank"
                rel="noreferrer"
                className="mt-2 inline-flex items-center gap-1 text-cyan-300 underline"
              >
                Open Printable PDF Certificate <ExternalLink className="h-3 w-3" />
              </a>
            </div>
          )}
        </div>

        {/* Step 2 */}
        <div className="flex flex-col justify-between rounded-2xl border border-slate-800 bg-panel/90 p-5 space-y-4">
          <div className="space-y-3">
            <div className="font-mono text-xs uppercase text-amber-400">Step 2 · Stress Test</div>
            <h3 className="font-semibold">Apply Channel Attack</h3>
            <select
              value={attack}
              onChange={(e) => setAttack(e.target.value)}
              className="w-full rounded-xl border border-slate-700 bg-panel2 px-3 py-2 text-xs text-slate-100"
            >
              <option value="noise">Additive Noise (20 dB SNR)</option>
              <option value="gain">Volume Attenuation (-6 dB)</option>
              <option value="lowpass">VoIP Lowpass (3.4 kHz)</option>
              <option value="resample">8 kHz Telephony Resample</option>
              <option value="crop">Trim / Crop (10% removed)</option>
            </select>
            <button
              onClick={runAttack}
              disabled={!markedBlob || busy !== ''}
              className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-amber-500 px-4 py-2.5 text-sm font-semibold text-slate-950 hover:bg-amber-400 disabled:opacity-40"
            >
              <Zap className="h-4 w-4" /> {busy === 'attack' ? 'Distorting...' : '2. Apply Channel Attack'}
            </button>
          </div>
          {attackedBlob && (
            <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-3 font-mono text-xs text-amber-200">
              ✓ Applied {attack.toUpperCase()} ({(attackedBlob.size / 1024).toFixed(1)} KB)
            </div>
          )}
        </div>

        {/* Step 3 */}
        <div className="flex flex-col justify-between rounded-2xl border border-slate-800 bg-panel/90 p-5 space-y-4">
          <div className="space-y-3">
            <div className="font-mono text-xs uppercase text-emerald-400">Step 3 · Verify</div>
            <h3 className="font-semibold">Two-Layer Verification</h3>
            <p className="text-xs text-slate-400">Extracts 128-bit watermark, checks Ed25519 signature, and scores passive AI spoof probability.</p>
            <button
              onClick={runVerify}
              disabled={!markedBlob || busy !== ''}
              className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-emerald-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-emerald-500 disabled:opacity-40"
            >
              <ShieldCheck className="h-4 w-4" /> {busy === 'verify' ? 'Verifying...' : '3. Verify Provenance'}
            </button>
          </div>
          {verifyRes && (
            <div className="rounded-xl border border-slate-700 bg-panel2 p-3 font-mono text-xs space-y-1">
              <div className={verifyRes.status === 'verified' ? 'font-bold text-emerald-400' : 'font-bold text-red-400'}>
                {verifyRes.status.toUpperCase()} ({Math.round((verifyRes.confidence || 0) * 100)}%)
              </div>
              <div className="text-slate-300">Issuer: {verifyRes.issuer_name || '—'}</div>
              <div className="text-slate-300">Ed25519: {String(verifyRes.signature_valid)}</div>
              {verifyRes.deepfake && (
                <div className="text-cyan-300">
                  AI Check: {verifyRes.deepfake.verdict} ({(verifyRes.deepfake.spoof_probability * 100).toFixed(1)}%)
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
