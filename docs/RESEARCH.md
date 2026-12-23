# TraceMark Research & Benchmark Notes

## 1. Foundational Neural Audio Watermarking Papers
- **AudioSeal (Meta FAIR, ICML 2024)** — *Proactive Detection of Voice Cloning with Localized Watermarking* (`arXiv:2401.17264`, MIT). Sample-level localized detection + auditory masking loss; limited to 16-bit payloads.
- **WavMark (Microsoft Research Asia, 2023)** — *WavMark: Watermarking for Audio Generation* (`arXiv:2308.12770`). Invertible neural network encoding 32 bits/sec at >38 dB SNR.
- **SilentCipher (Sony AI, 2024)** — *SilentCipher: Deep Audio Watermarking* (`arXiv:2406.03822`). Psychoacoustic thresholding + pseudo-differentiable MP3/AAC layers.
- **DeAR (AAAI 2023)** — *DeAR: A Deep-learning-based Audio Re-recording Resilient Watermarking* (`arXiv:2212.01106`). Differentiable reverberation/filtering layer for air-gap survival.

## 2. 2025–2026 Frontier: Neural Codec & Speech Enhancement Survival
Recent work (Latent-Mark, NeuMark, Cross-Codec Robustness) shows that naive waveform watermarks fail under neural audio codecs (EnCodec, DAC, Mimi, SNAC) and generative speech enhancers. TraceMark-Net v1 targets causal streaming (<30 ms), native 128-bit payloads, and differentiable codec/reverb/shift survival.

## 3. Measured Baseline Benchmarks (`python -m tracemark.eval`)

| Attack | `dsp-spread-spectrum` (22.16 dB) | `audioseal-16bit-chunked` (23.56 dB) |
| :--- | ---: | ---: |
| `clean` | 100.0% | 100.0% |
| `noise_20db` | 100.0% | 100.0% |
| `noise_10db` | 100.0% | 0.0% |
| `gain_0.5x` | 100.0% | 100.0% |
| `resample_8khz` | 100.0% | 100.0% |
| `lowpass_3400hz` | 0.0% | 0.0% |
| `crop_shift_0.25s` | 0.0% | 0.0% |
| `reverb_room` | 0.0% | 0.0% |
| **Clean FPR** | **0.00%** | **0.00%** |
