/**
 * TraceMark TypeScript / JavaScript SDK (v1.0)
 * Official client for Voice AI Watermarking, Deepfake Detection,
 * Voice Firewall, Executive Voiceprint Guard, and Audio Forensics.
 */

export interface TraceMarkConfig {
  baseUrl: string;
  apiKey?: string;
}

export interface FirewallDecision {
  action: "ALLOW" | "CHALLENGE" | "QUARANTINE" | "BLOCK";
  risk_score: number;
  triggered_rules: string[];
  summary: string;
}

export interface DeepfakeAssessment {
  verdict: "likely_synthetic" | "likely_human" | "uncertain";
  spoof_probability: number;
  authenticity_score: number;
  model_id: string;
  timeline: Array<{ start_sec: number; end_sec: number; spoof_probability: number }>;
}

export class TraceMarkClient {
  private baseUrl: string;
  private apiKey?: string;

  constructor(config: TraceMarkConfig) {
    this.baseUrl = config.baseUrl.replace(/\/+$/, "");
    this.apiKey = config.apiKey;
  }

  private headers(): Record<string, string> {
    return this.apiKey ? { Authorization: `Bearer ${this.apiKey}` } : {};
  }

  async evaluateFirewall(
    audio: Blob,
    policyId: "fintech_kyc" | "call_center_fraud" | "eu_ai_act_strict" | "media_moderation" = "call_center_fraud",
    filename = "audio.wav"
  ): Promise<{ decision: FirewallDecision; forensics: Record<string, unknown>; deepfake?: DeepfakeAssessment }> {
    const fd = new FormData();
    fd.append("policy_id", policyId);
    fd.append("audio", audio, filename);
    const res = await fetch(`${this.baseUrl}/v1/firewall/evaluate`, {
      method: "POST",
      headers: this.headers(),
      body: fd,
    });
    if (!res.ok) throw new Error(`Firewall evaluation failed: ${res.status}`);
    return res.json();
  }

  async detectDeepfake(audio: Blob, filename = "audio.wav"): Promise<DeepfakeAssessment> {
    const fd = new FormData();
    fd.append("audio", audio, filename);
    const res = await fetch(`${this.baseUrl}/v1/detect-deepfake`, {
      method: "POST",
      headers: this.headers(),
      body: fd,
    });
    if (!res.ok) throw new Error(`Deepfake detection failed: ${res.status}`);
    return res.json();
  }

  async enrollVoiceprint(audio: Blob, speakerName: string, role = "executive", organization?: string) {
    const fd = new FormData();
    fd.append("speaker_name", speakerName);
    fd.append("role", role);
    if (organization) fd.append("organization", organization);
    fd.append("audio", audio, "enroll.wav");
    const res = await fetch(`${this.baseUrl}/v1/voiceprints/enroll`, {
      method: "POST",
      headers: this.headers(),
      body: fd,
    });
    if (!res.ok) throw new Error(`Voiceprint enrollment failed: ${res.status}`);
    return res.json();
  }

  async verifyVoiceprint(audio: Blob, profileId?: string) {
    const fd = new FormData();
    if (profileId) fd.append("profile_id", profileId);
    fd.append("audio", audio, "probe.wav");
    const res = await fetch(`${this.baseUrl}/v1/voiceprints/verify`, {
      method: "POST",
      headers: this.headers(),
      body: fd,
    });
    if (!res.ok) throw new Error(`Voiceprint verification failed: ${res.status}`);
    return res.json();
  }

  async analyzeForensics(audio: Blob, filename = "audio.wav") {
    const fd = new FormData();
    fd.append("audio", audio, filename);
    const res = await fetch(`${this.baseUrl}/v1/forensics/analyze`, {
      method: "POST",
      headers: this.headers(),
      body: fd,
    });
    if (!res.ok) throw new Error(`Forensics failed: ${res.status}`);
    return res.json();
  }
}
