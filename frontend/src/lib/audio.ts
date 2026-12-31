/** Browser PCM WAV encoder & synthetic audio generator for 1-click testing. */

export function encodePcmWav(samples: Float32Array, sr: number): Blob {
  const buf = new ArrayBuffer(44 + samples.length * 2)
  const v = new DataView(buf)
  const ws = (o: number, s: string) => {
    for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i))
  }
  ws(0, 'RIFF')
  v.setUint32(4, 36 + samples.length * 2, true)
  ws(8, 'WAVE')
  ws(12, 'fmt ')
  v.setUint32(16, 16, true)
  v.setUint16(20, 1, true)
  v.setUint16(22, 1, true)
  v.setUint32(24, sr, true)
  v.setUint32(28, sr * 2, true)
  v.setUint16(32, 2, true)
  v.setUint16(34, 16, true)
  ws(36, 'data')
  v.setUint32(40, samples.length * 2, true)
  for (let i = 0; i < samples.length; i++) {
    v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, samples[i])) * 32767, true)
  }
  return new Blob([buf], { type: 'audio/wav' })
}

export function generateDemoWav(durationSec = 3, sr = 16000): Blob {
  const n = durationSec * sr
  const samples = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    const t = i / sr
    const env = 0.5 + 0.5 * Math.sin(2 * Math.PI * 3.0 * t)
    samples[i] =
      env *
      (0.35 * Math.sin(2 * Math.PI * 220 * t) +
        0.25 * Math.sin(2 * Math.PI * 440 * t) +
        0.15 * Math.sin(2 * Math.PI * 660 * t))
  }
  return encodePcmWav(samples, sr)
}
