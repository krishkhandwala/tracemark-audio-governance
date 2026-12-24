from tracemark.eval import attack_gain, attack_noise, generate_synthetic_clip
from tracemark.fingerprint import compute_acoustic_fingerprint, fingerprint_similarity


def test_acoustic_fingerprint_stability_and_separation():
    clip_a = generate_synthetic_clip(seed=1, seconds=3.0)
    clip_b = generate_synthetic_clip(seed=99, seconds=3.0)

    fp_a = compute_acoustic_fingerprint(clip_a)
    fp_a_noisy = compute_acoustic_fingerprint(attack_noise(20.0)(attack_gain(0.5)(clip_a)))
    fp_b = compute_acoustic_fingerprint(clip_b)

    assert len(fp_a) == 16  # 64-bit hex
    assert fingerprint_similarity(fp_a, fp_a) == 1.0
    assert fingerprint_similarity(fp_a, fp_a_noisy) >= 0.75
    assert fingerprint_similarity(fp_a, fp_b) < fingerprint_similarity(fp_a, fp_a_noisy)
