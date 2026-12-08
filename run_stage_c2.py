"""Generate the Stage C2 plots, audio exports, and comparison metrics."""

from __future__ import annotations

from array import array
import csv
import math
from pathlib import Path
import sys
import wave

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from signals_project import (
    Q1_CHANNEL_TAPS,
    Q2_CHANNEL_TAPS,
    Q2_SAMPLE_RATE,
    Q2_SEGMENT_SAMPLES,
    absolute_error_sum,
    first_audio_segment,
    impulse_response,
    inverse_fir_by_magnitude,
    inverse_fir_by_nonzero_count,
    inverse_impulse_response,
    linear_convolve,
    load_q2_audio,
    rectangular_pulse,
)
from itertools import islice


PROJECT_DIR = Path(__file__).resolve().parent
INPUT_WAV = PROJECT_DIR / "MohsenChavoshi_MonoTrack.wav"
OUTPUT_DIR = PROJECT_DIR / "outputs"
Q1_PULSE_LENGTH = 10
Q1_INVERSE_PLOT_SAMPLES = 31
Q2_FIR_COUNTS = (40, 80)


def quality_metrics(reference: list[float] | tuple[int, ...],
                    recovered: list[float]) -> tuple[float, float, float]:
    """Return MAE, RMSE, and maximum error over the reference-length prefix."""
    if not reference:
        raise ValueError("The reference interval must not be empty")
    if len(recovered) < len(reference):
        raise ValueError("Recovered output is shorter than the comparison interval")

    absolute_errors = [abs(float(actual) - float(estimate))
                       for actual, estimate in zip(reference, recovered)]
    mae = sum(absolute_errors) / len(reference)
    rmse = math.sqrt(sum(error * error for error in absolute_errors) / len(reference))
    maximum_error = max(absolute_errors)
    return mae, rmse, maximum_error


def write_pcm16_wav(path: Path, samples: list[float] | tuple[int, ...],
                    sample_rate: int) -> float:
    """Write mono PCM16, scaling only this export if values exceed PCM16 range."""
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if not samples:
        raise ValueError("Cannot export an empty signal")

    values = [float(sample) for sample in samples]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("WAV samples must all be finite")

    positive_peak = max(values)
    negative_peak = min(values)
    scale = 1.0
    if positive_peak > 32767:
        scale = min(scale, 32767 / positive_peak)
    if negative_peak < -32768:
        scale = min(scale, 32768 / -negative_peak)

    pcm_values = [round(value * scale) for value in values]
    if any(value < -32768 or value > 32767 for value in pcm_values):
        raise OverflowError("PCM16 conversion would exceed the representable range")

    pcm = array("h", pcm_values)
    if pcm.itemsize != 2:
        raise RuntimeError("This platform does not provide 16-bit array elements")
    if sys.byteorder != "little":
        pcm.byteswap()

    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())
    return scale


def save_q1_plots(output_dir: Path, inverse: list[float], fir_01: list[tuple[int, float]],
                  fir_001: list[tuple[int, float]], residual_01: list[float],
                  residual_001: list[float], pulse: list[float], channel_output: list[float],
                  equalized_01: list[float], equalized_001: list[float],
                  error_01: float, error_001: float) -> None:
    """Save the three Q1 figures from already-computed signal sequences."""
    sample_indices = range(len(inverse))
    figure, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    axes[0].stem(sample_indices, inverse, basefmt=" ", label="Exact causal inverse")
    axes[0].set_title("Q1 causal inverse impulse response (n = 0 to 30)")
    axes[0].legend(loc="upper right")
    for ax, taps, label in (
        (axes[1], fir_01, "FIR, ε = 0.1"),
        (axes[2], fir_001, "FIR, ε = 0.01"),
    ):
        ax.stem([n for n, _ in taps], [value for _, value in taps], basefmt=" ", label=label)
        ax.set_title(label)
        ax.legend(loc="upper right")
    for ax in axes:
        ax.set_ylabel("Amplitude")
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Sample index n")
    figure.tight_layout()
    figure.savefig(output_dir / "q1_inverse_responses.png", dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=False)
    for ax, residual, label in (
        (axes[0], residual_01, "Channel * inverse FIR, ε = 0.1"),
        (axes[1], residual_001, "Channel * inverse FIR, ε = 0.01"),
    ):
        ax.stem(range(len(residual)), residual, basefmt=" ", label=label)
        ax.axhline(0, color="black", linewidth=0.7)
        ax.set_title(label)
        ax.set_ylabel("Amplitude")
        ax.set_xlabel("Sample index n")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")
    figure.tight_layout()
    figure.savefig(output_dir / "q1_channel_inverse_residuals.png", dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(3, 1, figsize=(10, 9))
    axes[0].stem(range(len(pulse)), pulse, basefmt=" ", label="Input pulse")
    axes[0].stem(range(len(channel_output)), channel_output, linefmt="C1-",
                 markerfmt="C1s", basefmt=" ", label="Channel output")
    axes[0].set_title("Ten-sample rectangular pulse and channel output")
    axes[0].legend(loc="upper right")

    axes[1].stem(range(len(pulse)), pulse, basefmt=" ", label="Input pulse")
    axes[1].stem(range(len(equalized_01)), equalized_01, linefmt="C1-",
                 markerfmt="C1o", basefmt=" ", label=f"ε = 0.1, E₁ = {error_01:g}")
    axes[1].stem(range(len(equalized_001)), equalized_001, linefmt="C2-",
                 markerfmt="C2s", basefmt=" ", label=f"ε = 0.01, E₂ = {error_001:g}")
    axes[1].set_title("Equalized pulse outputs, including full tails")
    axes[1].legend(loc="upper right")

    errors_01 = [abs((pulse[n] if n < len(pulse) else 0.0)
                     - (equalized_01[n] if n < len(equalized_01) else 0.0))
                 for n in range(max(len(pulse), len(equalized_01)))]
    errors_001 = [abs((pulse[n] if n < len(pulse) else 0.0)
                      - (equalized_001[n] if n < len(equalized_001) else 0.0))
                  for n in range(max(len(pulse), len(equalized_001)))]
    axes[2].stem(range(len(errors_01)), errors_01, linefmt="C1-",
                 markerfmt="C1o", basefmt=" ", label=f"ε = 0.1, sum = {error_01:g}")
    axes[2].stem(range(len(errors_001)), errors_001, linefmt="C2-",
                 markerfmt="C2s", basefmt=" ", label=f"ε = 0.01, sum = {error_001:g}")
    axes[2].set_title("Absolute sample error (zero-extended comparison)")
    axes[2].set_xlabel("Sample index n")
    axes[2].legend(loc="upper right")
    axes[0].set_ylabel("Amplitude")
    axes[1].set_ylabel("Amplitude")
    axes[2].set_ylabel("Absolute error")
    for ax in axes:
        ax.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_dir / "q1_pulse_equalization.png", dpi=160)
    plt.close(figure)


def save_q2_plots(output_dir: Path, original: tuple[int, ...], channel_output: list[float],
                  recovered_40: list[float], recovered_80: list[float]) -> None:
    """Save full-tail waveforms and a same-interval recovery comparison."""
    signals = (
        ("Original 15-second input", original),
        ("Channel output", channel_output),
        ("Recovered output, 40 nonzero FIR coefficients", recovered_40),
        ("Recovered output, 80 nonzero FIR coefficients", recovered_80),
    )
    sample_limit = max(len(samples) for _, samples in signals)
    figure, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    for ax, (title, samples) in zip(axes, signals):
        ax.plot(range(len(samples)), samples, linewidth=0.55)
        ax.axvspan(Q2_SEGMENT_SAMPLES, sample_limit, color="gray", alpha=0.12,
                   label="After original 15-second interval")
        ax.axvline(Q2_SEGMENT_SAMPLES, color="black", linestyle="--", linewidth=0.9)
        ax.set_xlim(0, sample_limit)
        ax.set_title(f"{title} ({len(samples)} samples)")
        ax.set_ylabel("Amplitude (PCM counts)")
        ax.grid(True, alpha=0.25)
    axes[-1].xaxis.set_major_formatter(
        FuncFormatter(lambda sample_index, _: f"{sample_index / Q2_SAMPLE_RATE:.1f}")
    )
    axes[-1].set_xlabel("Time (seconds), zero-delay aligned")
    axes[0].legend(loc="upper right")
    figure.tight_layout()
    figure.savefig(output_dir / "q2_full_waveforms.png", dpi=160)
    plt.close(figure)

    comparison_indices = range(Q2_SEGMENT_SAMPLES)
    figure, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    axes[0].plot(comparison_indices, original, linewidth=0.7, label="Original input")
    axes[0].plot(comparison_indices, recovered_40[:Q2_SEGMENT_SAMPLES],
                 linewidth=0.55, alpha=0.8, label="40 nonzero FIR coefficients")
    axes[0].plot(comparison_indices, recovered_80[:Q2_SEGMENT_SAMPLES],
                 linewidth=0.55, alpha=0.8, label="80 nonzero FIR coefficients")
    axes[0].set_title("Input and recovered waveforms (samples 0 through 132299)")
    axes[0].set_ylabel("Amplitude (PCM counts)")
    axes[0].legend(loc="upper right")

    for ax, recovered, tap_count in (
        (axes[1], recovered_40, 40),
        (axes[2], recovered_80, 80),
    ):
        absolute_error = [abs(float(recovered[n]) - float(original[n]))
                          for n in comparison_indices]
        ax.plot(comparison_indices, absolute_error, linewidth=0.6)
        ax.set_title(f"Absolute recovery error, {tap_count} nonzero FIR coefficients")
        ax.set_ylabel("Absolute error")
        ax.grid(True, alpha=0.3)

    axes[-1].xaxis.set_major_formatter(
        FuncFormatter(lambda sample_index, _: f"{sample_index / Q2_SAMPLE_RATE:.1f}")
    )
    axes[-1].set_xlabel("Time (seconds), zero-delay aligned; all panels use first 15 seconds")
    for ax in axes:
        ax.set_xlim(0, Q2_SEGMENT_SAMPLES)
        ax.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_dir / "q2_recovery_15s_comparison.png", dpi=160)
    plt.close(figure)


def write_quality_metrics(path: Path, original: tuple[int, ...], channel_output: list[float],
                          recovered_outputs: tuple[
                              tuple[int, list[float], list[tuple[int, float]], float], ...
                          ],
                          original_scale: float, channel_scale: float) -> None:
    """Save first-15-second zero-delay metrics and FIR/export details as CSV."""
    fieldnames = (
        "fir_nonzero_coefficients",
        "last_nonzero_fir_index",
        "comparison_interval",
        "original_samples",
        "channel_output_samples",
        "recovered_output_samples",
        "mae",
        "rmse",
        "maximum_absolute_error",
        "original_wav_scale_playback_only",
        "channel_wav_scale_playback_only",
        "recovered_wav_scale_playback_only",
    )
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for tap_count, recovered, fir, export_scale in recovered_outputs:
            mae, rmse, maximum_error = quality_metrics(original, recovered)
            writer.writerow({
                "fir_nonzero_coefficients": tap_count,
                "last_nonzero_fir_index": fir[-1][0],
                "comparison_interval": "samples 0 through 132299; zero-delay aligned",
                "original_samples": len(original),
                "channel_output_samples": len(channel_output),
                "recovered_output_samples": len(recovered),
                "mae": f"{mae:.12g}",
                "rmse": f"{rmse:.12g}",
                "maximum_absolute_error": f"{maximum_error:.12g}",
                "original_wav_scale_playback_only": f"{original_scale:.12g}",
                "channel_wav_scale_playback_only": f"{channel_scale:.12g}",
                "recovered_wav_scale_playback_only": f"{export_scale:.12g}",
            })


def run_stage_c2(output_dir: Path = OUTPUT_DIR) -> None:
    """Run the approved Q1/Q2 workflow and write all Stage C2 deliverables."""
    output_dir.mkdir(parents=True, exist_ok=True)

    inverse = list(islice(inverse_impulse_response(Q1_CHANNEL_TAPS), Q1_INVERSE_PLOT_SAMPLES))
    fir_01 = inverse_fir_by_magnitude(Q1_CHANNEL_TAPS, 0.1)
    fir_001 = inverse_fir_by_magnitude(Q1_CHANNEL_TAPS, 0.01)
    q1_channel = impulse_response(Q1_CHANNEL_TAPS)
    residual_01 = linear_convolve(q1_channel, fir_01)
    residual_001 = linear_convolve(q1_channel, fir_001)
    pulse = rectangular_pulse(Q1_PULSE_LENGTH)
    pulse_channel_output = linear_convolve(pulse, Q1_CHANNEL_TAPS)
    equalized_01 = linear_convolve(pulse_channel_output, fir_01)
    equalized_001 = linear_convolve(pulse_channel_output, fir_001)
    error_01 = absolute_error_sum(pulse, equalized_01)
    error_001 = absolute_error_sum(pulse, equalized_001)
    save_q1_plots(
        output_dir, inverse, fir_01, fir_001, residual_01, residual_001,
        pulse, pulse_channel_output, equalized_01, equalized_001, error_01, error_001,
    )

    audio = load_q2_audio(INPUT_WAV)
    original = first_audio_segment(audio, Q2_SEGMENT_SAMPLES)
    channel_output = linear_convolve(original, Q2_CHANNEL_TAPS)
    recovered_outputs = []
    for tap_count in Q2_FIR_COUNTS:
        fir = inverse_fir_by_nonzero_count(Q2_CHANNEL_TAPS, tap_count)
        recovered = linear_convolve(channel_output, fir)
        recovered_outputs.append((tap_count, recovered, fir))

    original_scale = write_pcm16_wav(
        output_dir / "original_input_15s.wav", original, Q2_SAMPLE_RATE
    )
    channel_scale = write_pcm16_wav(
        output_dir / "channel_output.wav", channel_output, Q2_SAMPLE_RATE
    )
    scale_40 = write_pcm16_wav(
        output_dir / "recovered_40_nonzero_taps.wav", recovered_outputs[0][1], Q2_SAMPLE_RATE
    )
    scale_80 = write_pcm16_wav(
        output_dir / "recovered_80_nonzero_taps.wav", recovered_outputs[1][1], Q2_SAMPLE_RATE
    )

    save_q2_plots(output_dir, original, channel_output,
                  recovered_outputs[0][1], recovered_outputs[1][1])
    write_quality_metrics(
        output_dir / "q2_quality_metrics.csv", original, channel_output,
        ((40, recovered_outputs[0][1], recovered_outputs[0][2], scale_40),
         (80, recovered_outputs[1][1], recovered_outputs[1][2], scale_80)),
        original_scale, channel_scale,
    )


if __name__ == "__main__":
    run_stage_c2()
