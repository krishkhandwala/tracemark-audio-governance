"""Real-Time Voice Firewall & Risk Policy Engine.

Combines all TraceMark Ecosystem signals into a single actionable decision:
  ALLOW | CHALLENGE | QUARANTINE | BLOCK
with a 0-100 risk score and explicit triggered policy rules.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class FirewallPolicy:
    policy_id: str
    name: str
    description: str
    require_watermark: bool = False
    block_spoof_threshold: float = 0.70
    challenge_spoof_threshold: float = 0.45
    max_splice_anomalies: int = 2
    max_replay_risk: float = 0.65
    block_on_clone_alert: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "name": self.name,
            "description": self.description,
            "require_watermark": self.require_watermark,
            "block_spoof_threshold": self.block_spoof_threshold,
            "challenge_spoof_threshold": self.challenge_spoof_threshold,
            "max_splice_anomalies": self.max_splice_anomalies,
            "max_replay_risk": self.max_replay_risk,
            "block_on_clone_alert": self.block_on_clone_alert,
        }


BUILTIN_POLICIES: dict[str, FirewallPolicy] = {
    "fintech_kyc": FirewallPolicy(
        policy_id="fintech_kyc",
        name="Fintech & Banking Voice KYC",
        description="Strict anti-deepfake, anti-replay, and VIP clone protection for wire transfers & voice auth.",
        require_watermark=False,
        block_spoof_threshold=0.55,
        challenge_spoof_threshold=0.35,
        max_splice_anomalies=1,
        max_replay_risk=0.50,
        block_on_clone_alert=True,
    ),
    "call_center_fraud": FirewallPolicy(
        policy_id="call_center_fraud",
        name="Call Center Fraud Shield",
        description="Real-time inbound caller defense against AI voice clones and spliced recordings.",
        require_watermark=False,
        block_spoof_threshold=0.65,
        challenge_spoof_threshold=0.42,
        max_splice_anomalies=2,
        max_replay_risk=0.65,
        block_on_clone_alert=True,
    ),
    "eu_ai_act_strict": FirewallPolicy(
        policy_id="eu_ai_act_strict",
        name="EU AI Act Article 50 Publishing Gate",
        description="Requires valid Ed25519 watermark provenance for published synthetic media.",
        require_watermark=True,
        block_spoof_threshold=0.80,
        challenge_spoof_threshold=0.50,
        max_splice_anomalies=3,
        max_replay_risk=0.80,
        block_on_clone_alert=True,
    ),
    "media_moderation": FirewallPolicy(
        policy_id="media_moderation",
        name="Social & Media Trust & Safety",
        description="Quarantines high-confidence un-watermarked synthetic audio for human review.",
        require_watermark=False,
        block_spoof_threshold=0.78,
        challenge_spoof_threshold=0.48,
        max_splice_anomalies=2,
        max_replay_risk=0.75,
        block_on_clone_alert=True,
    ),
}


def evaluate_voice_firewall(
    policy_id: str,
    verification: dict[str, Any] | None,
    deepfake: dict[str, Any] | None,
    forensics: dict[str, Any],
    voiceprint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate all signals against the selected policy and return an enforcement verdict."""
    policy = BUILTIN_POLICIES.get(policy_id, BUILTIN_POLICIES["call_center_fraud"])
    triggered_rules: list[str] = []
    risk_score = 0

    # 1. Cryptographic Watermark & Revocation check
    wm_status = (verification or {}).get("status")
    if wm_status == "revoked_key":
        risk_score += 85
        triggered_rules.append("REVOKED_SIGNING_KEY: Asset was signed with a revoked Ed25519 key.")
    elif wm_status == "invalid_proof":
        risk_score += 80
        triggered_rules.append("INVALID_PROVENANCE_SIGNATURE: Cryptographic signature verification failed.")
    elif policy.require_watermark and wm_status != "verified":
        risk_score += 65
        triggered_rules.append("MISSING_REQUIRED_WATERMARK: Policy requires verified Ed25519 provenance.")

    # 2. Passive Deepfake + Temporal Splice Localization check
    if deepfake:
        spoof_p = float(deepfake.get("spoof_probability", 0.0))
        timeline = deepfake.get("timeline") or []
        max_window_spoof = max([float(s.get("spoof_probability", 0.0)) for s in timeline], default=spoof_p)

        if spoof_p >= policy.block_spoof_threshold:
            risk_score += 75
            triggered_rules.append(
                f"SYNTHETIC_VOICE_DETECTED: Global spoof probability {spoof_p*100:.1f}% >= {policy.block_spoof_threshold*100:.0f}%."
            )
        elif spoof_p >= policy.challenge_spoof_threshold:
            risk_score += 40
            triggered_rules.append(
                f"SUSPICIOUS_SYNTHETIC_SCORE: Spoof probability {spoof_p*100:.1f}% exceeds challenge threshold."
            )

        if max_window_spoof >= policy.block_spoof_threshold and spoof_p < policy.block_spoof_threshold:
            risk_score += 50
            triggered_rules.append(
                f"PARTIAL_DEEPFAKE_SPLICE: Local 2s window spiked to {max_window_spoof*100:.1f}% AI probability."
            )

    # 3. Executive Voiceprint Clone Attack check
    if voiceprint and voiceprint.get("clone_attack_alert"):
        risk_score += 95
        triggered_rules.append(voiceprint.get("alert_message") or "EXECUTIVE_VOICE_CLONE_ATTACK")

    # 4. Signal Forensics (Replay & Splice discontinuities)
    anomalies = forensics.get("splice_anomalies") or []
    if len(anomalies) > policy.max_splice_anomalies:
        risk_score += 30
        triggered_rules.append(
            f"AUDIO_SPLICE_ANOMALIES: Detected {len(anomalies)} abrupt energy/noise-floor discontinuities."
        )
    replay_risk = float(forensics.get("replay_risk_score", 0.0))
    if replay_risk >= policy.max_replay_risk:
        risk_score += 25
        triggered_rules.append(f"HIGH_REPLAY_RISK: Acoustic replay risk score {replay_risk*100:.0f}%.")

    risk_score = min(100, risk_score)
    if risk_score >= 70:
        action = "BLOCK"
    elif risk_score >= 45:
        action = "QUARANTINE"
    elif risk_score >= 25:
        action = "CHALLENGE"
    else:
        action = "ALLOW"

    return {
        "action": action,
        "risk_score": risk_score,
        "policy": policy.to_dict(),
        "triggered_rules": triggered_rules,
        "summary": (
            f"{action} (Risk {risk_score}/100) under '{policy.name}'"
            + (f" — {len(triggered_rules)} rule(s) triggered." if triggered_rules else " — all checks passed.")
        ),
    }
