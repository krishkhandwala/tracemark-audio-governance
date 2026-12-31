import { useEffect, useRef, useState } from 'react'
import { Activity, Mic, MicOff, Radio, ShieldAlert, ShieldCheck } from 'lucide-react'
import { encodePcmWav } from '../lib/audio'

interface StreamVerdict {
  chunk: number
  action: 'ALLOW' | 'CHALLENGE' | 'QUARANTINE' | 'BLOCK'
  risk_score: number
  triggered_rules: string[]
  snr_db: number
  spoof_probability: number | null
}

export function LiveCallGuard() {
  const [streaming, setStreaming] = useState(false)
  const [status, setStatus] = useState('Idle — click Start Live Call Guard to stream mic audio over WebSocket.')
  const [events, setEvents] = useState<StreamVerdict[]>([])
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const wsRef = useRef<WebSocket | null>(null)
  const stopRef = useRef<(() => void) | null>(null)

  useEffect(() => {
    return () => {
      stopRef.current?.()
    }
  }, [])

  async function startStream() {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
      const ws = new WebSocket(`${proto}//${window.location.host}/v1/stream/guard`)
      wsRef.current = ws

      const audioCtx = new AudioContext({ sampleRate: 16000 })
      const source = audioCtx.createMediaStreamSource(stream)
      const analyser = audioCtx.createAnalyser()
      analyser.fftSize = 1024
      source.connect(analyser)

      const proc = audioCtx.createScriptProcessor(4096, 1, 1)
      let buffer: Float32Array[] = []
      let sampleCount = 0

      proc.onaudioprocess = (e) => {
        const ch = new Float32Array(e.inputBuffer.getChannelData(0))
        buffer.push(ch)
        sampleCount += ch.length
        // Send 2-second chunks to /v1/stream/guard
        if (sampleCount >= 32000 && ws.readyState === WebSocket.OPEN) {
          const merged = new Float32Array(sampleCount)
          let off = 0
          for (const c of buffer) {
            merged.set(c, off)
            off += c.length
          }
          buffer = []
          sampleCount = 0
          encodePcmWav(merged, 16000)
            .arrayBuffer()
            .then((ab) => ws.send(ab))
        }
      }
      source.connect(proc)
      proc.connect(audioCtx.destination)

      // Live oscilloscope animation
      let animId = 0
      const dataArray = new Uint8Array(analyser.frequencyBinCount)
      const draw = () => {
        animId = requestAnimationFrame(draw)
        const canvas = canvasRef.current
        if (!canvas) return
        const ctx = canvas.getContext('2d')
        if (!ctx) return
        analyser.getByteTimeDomainData(dataArray)
        ctx.fillStyle = '#050811'
        ctx.fillRect(0, 0, canvas.width, canvas.height)
        ctx.lineWidth = 2
        ctx.strokeStyle = '#22d3ee'
        ctx.beginPath()
        const slice = canvas.width / dataArray.length
        let x = 0
        for (let i = 0; i < dataArray.length; i++) {
          const v = dataArray[i] / 128.0
          const y = (v * canvas.height) / 2
          if (i === 0) ctx.moveTo(x, y)
          else ctx.lineTo(x, y)
          x += slice
        }
        ctx.stroke()
      }
      draw()

      ws.onopen = () => setStatus('Connected to WS /v1/stream/guard — analyzing 2s live audio chunks...')
      ws.onmessage = (ev) => {
        const msg: StreamVerdict = JSON.parse(ev.data)
        setEvents((prev) => [msg, ...prev].slice(0, 20))
      }
      ws.onerror = () => setStatus('WebSocket error — ensure FastAPI backend is running on port 8000.')

      stopRef.current = () => {
        cancelAnimationFrame(animId)
        proc.disconnect()
        source.disconnect()
        stream.getTracks().forEach((t) => t.stop())
        ws.close()
        audioCtx.close()
        setStreaming(false)
        setStatus('Stream stopped.')
      }
      setStreaming(true)
    } catch (err) {
      setStatus(`Microphone error: ${(err as Error).message}`)
    }
  }

  const latest = events[0]

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold tracking-tight">Live WebSocket Call Guard</h2>
          <p className="text-sm text-slate-400">
            Real-time VoIP / microphone stream protection powered by <code className="text-cyan-400">WS /v1/stream/guard</code>
          </p>
        </div>
        {!streaming ? (
          <button
            onClick={startStream}
            className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-indigo-500 to-cyan-500 px-5 py-2.5 text-sm font-semibold text-white shadow-lg shadow-indigo-500/20 hover:opacity-95"
          >
            <Mic className="h-4 w-4" /> Start Live Call Guard
          </button>
        ) : (
          <button
            onClick={() => stopRef.current?.()}
            className="inline-flex items-center gap-2 rounded-xl border border-red-500/40 bg-red-500/15 px-5 py-2.5 text-sm font-semibold text-red-300 hover:bg-red-500/25"
          >
            <MicOff className="h-4 w-4" /> Stop Stream
          </button>
        )}
      </div>

      <div className="rounded-2xl border border-slate-800 bg-panel/90 p-5">
        <div className="mb-3 flex items-center justify-between text-xs text-slate-400">
          <span className="flex items-center gap-2 font-mono">
            <Radio className={`h-3.5 w-3.5 ${streaming ? 'animate-pulse text-emerald-400' : 'text-slate-500'}`} />
            {status}
          </span>
          {latest && (
            <span
              className={`rounded-full px-3 py-0.5 font-mono font-bold ${
                latest.action === 'ALLOW'
                  ? 'bg-emerald-500/15 text-emerald-400'
                  : 'bg-red-500/15 text-red-400'
              }`}
            >
              {latest.action} · RISK {latest.risk_score}/100
            </span>
          )}
        </div>
        <canvas ref={canvasRef} width={960} height={140} className="w-full rounded-xl border border-slate-800 bg-[#050811]" />
      </div>

      <div className="rounded-2xl border border-slate-800 bg-panel/90 p-5">
        <h3 className="mb-3 flex items-center gap-2 text-sm font-semibold text-slate-200">
          <Activity className="h-4 w-4 text-cyan-400" /> Live Chunk Telemetry Stream
        </h3>
        {events.length === 0 ? (
          <p className="text-sm text-slate-500">No chunks received yet. Start the live mic stream to inspect real-time verdicts.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-2 pr-4">Chunk</th>
                  <th className="py-2 pr-4">Decision</th>
                  <th className="py-2 pr-4">Risk</th>
                  <th className="py-2 pr-4">AI Spoof</th>
                  <th className="py-2 pr-4">SNR</th>
                  <th className="py-2">Triggered Rules</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 font-mono">
                {events.map((e) => (
                  <tr key={e.chunk}>
                    <td className="py-2 pr-4 text-slate-400">#{e.chunk}</td>
                    <td className="py-2 pr-4">
                      <span className={`inline-flex items-center gap-1 font-bold ${e.action === 'ALLOW' ? 'text-emerald-400' : 'text-red-400'}`}>
                        {e.action === 'ALLOW' ? <ShieldCheck className="h-3.5 w-3.5" /> : <ShieldAlert className="h-3.5 w-3.5" />}
                        {e.action}
                      </span>
                    </td>
                    <td className="py-2 pr-4">{e.risk_score}/100</td>
                    <td className="py-2 pr-4">{e.spoof_probability != null ? `${(e.spoof_probability * 100).toFixed(1)}%` : '—'}</td>
                    <td className="py-2 pr-4">{e.snr_db} dB</td>
                    <td className="py-2 text-slate-400">{e.triggered_rules.join('; ') || 'Clean'}</td>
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
