from tracemark.eval import (
    attack_clean,
    attack_gain,
    attack_noise,
    bit_error_rate,
    evaluate_engine,
    format_markdown_report,
    generate_synthetic_clip,
)
from tracemark.infrastructure.ml.dsp_engine import SpreadSpectrumWatermarkEngine


def test_bit_error_rate():
    assert bit_error_rate(b"\x00" * 16, b"\x00" * 16) == 0.0
    assert bit_error_rate(b"\x00" * 16, b"\xff" * 16) == 1.0
    assert bit_error_rate(b"\x00" * 16, b"\x01" + b"\x00" * 15) == 1 / 128


def test_eval_harness_runs_on_dsp_engine():
    engine = SpreadSpectrumWatermarkEngine()
    clips = [generate_synthetic_clip(seed=i, seconds=3.0) for i in range(2)]
    attacks = {
        "clean": attack_clean,
        "gain_0.5x": attack_gain(0.5),
        "noise_20db": attack_noise(20.0),
    }
    report = evaluate_engine(engine, clips, attacks=attacks)

    assert report.engine_name == "dsp-spread-spectrum"
    assert report.num_clips == 2
    assert report.clean_false_positive_rate == 0.0
    assert report.mean_snr_db > 15.0

    by_name = {a.attack: a for a in report.attacks}
    assert by_name["clean"].exact_payload_rate == 1.0
    assert by_name["gain_0.5x"].exact_payload_rate == 1.0

    md = format_markdown_report(report)
    assert "TraceMark Evaluation Report" in md
    assert "`clean`" in md
