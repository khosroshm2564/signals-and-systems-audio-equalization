"""Core signal operations for the Signals and Systems assignment."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import chain, repeat
from pathlib import Path
import struct
from typing import Iterable, Iterator, Sequence
import wave


Tap = tuple[int, float]

Q1_CHANNEL_TAPS: tuple[Tap, ...] = ((0, 1.0), (3, 0.5))
Q1_THRESHOLDS = (0.1, 0.01)

Q2_SAMPLE_RATE = 8820
Q2_FIRST_DELAY = 3528
Q2_SECOND_DELAY = 8820
Q2_SEGMENT_SAMPLES = 132300
Q2_CHANNEL_TAPS: tuple[Tap, ...] = (
    (0, 0.9),
    (Q2_FIRST_DELAY, 0.75),
    (Q2_SECOND_DELAY, 0.2),
)


@dataclass(frozen=True)
class WavAudio:
    """Metadata and decoded samples from a mono 16-bit PCM WAV file."""

    sample_rate: int
    channels: int
    bits_per_sample: int
    samples: tuple[int, ...]


def _validate_taps(taps: Sequence[Tap]) -> None:
    if not taps:
        raise ValueError("At least one impulse-response tap is required")
    delays = [delay for delay, _ in taps]
    if delays[0] != 0:
        raise ValueError("The channel must have a tap at delay zero")
    if any(delay < 0 for delay in delays):
        raise ValueError("Tap delays must be nonnegative")
    if delays != sorted(delays) or len(set(delays)) != len(delays):
        raise ValueError("Tap delays must be unique and sorted")
    if taps[0][1] == 0:
        raise ValueError("The zero-delay channel coefficient must be nonzero")


def causal_lti_filter(channel_taps: Sequence[Tap], samples: Iterable[float]) -> Iterator[float]:
    """Yield the causal output of the inverse filter for a finite input stream.

    If ``h[0]`` is the zero-delay channel coefficient, this evaluates
    ``x[n] = (y[n] - sum(h[k] * x[n-k])) / h[0]``. Missing negative-time
    outputs are zero, which supplies the causal zero initial conditions.
    """
    _validate_taps(channel_taps)
    direct_coefficient = channel_taps[0][1]
    output: list[float] = []

    for n, sample in enumerate(samples):
        feedback = sum(
            coefficient * output[n - delay]
            for delay, coefficient in channel_taps[1:]
            if delay <= n
        )
        value = (float(sample) - feedback) / direct_coefficient
        output.append(value)
        yield value


def inverse_impulse_response(channel_taps: Sequence[Tap]) -> Iterator[float]:
    """Yield the causal inverse impulse response, including structural zeros."""
    return causal_lti_filter(channel_taps, chain((1.0,), repeat(0.0)))


def inverse_fir_by_magnitude(channel_taps: Sequence[Tap], epsilon: float) -> list[Tap]:
    """Retain inverse-response taps through the first nonzero below epsilon."""
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")

    retained: list[Tap] = []
    for n, coefficient in enumerate(inverse_impulse_response(channel_taps)):
        if coefficient == 0.0:
            continue
        if abs(coefficient) < epsilon:
            break
        retained.append((n, coefficient))

    if not retained:
        raise ValueError("epsilon removed every inverse-response tap")
    return retained


def inverse_fir_by_nonzero_count(channel_taps: Sequence[Tap], count: int) -> list[Tap]:
    """Return the first ``count`` nonzero coefficients of a causal inverse."""
    if count <= 0:
        raise ValueError("count must be positive")

    retained: list[Tap] = []
    for n, coefficient in enumerate(inverse_impulse_response(channel_taps)):
        if coefficient != 0.0:
            retained.append((n, coefficient))
            if len(retained) == count:
                return retained
    raise RuntimeError("The inverse response ended before the requested tap count")


def impulse_response(taps: Sequence[Tap]) -> list[float]:
    """Convert sparse impulse-response taps to a dense causal sequence."""
    _validate_taps(taps)
    response = [0.0] * (taps[-1][0] + 1)
    for delay, coefficient in taps:
        response[delay] = coefficient
    return response


def linear_convolve(signal: Sequence[float], kernel_taps: Sequence[Tap]) -> list[float]:
    """Compute full linear convolution with a sparse causal kernel."""
    _validate_taps(kernel_taps)
    if not signal:
        return []

    output = [0.0] * (len(signal) + kernel_taps[-1][0])
    for delay, coefficient in kernel_taps:
        for n, sample in enumerate(signal):
            output[n + delay] += float(sample) * coefficient
    return output


def rectangular_pulse(length: int) -> list[float]:
    """Return a unit-height causal pulse with the requested number of samples."""
    if length <= 0:
        raise ValueError("length must be positive")
    return [1.0] * length


def absolute_error_sum(reference: Sequence[float], estimate: Sequence[float]) -> float:
    """Sum absolute sample error, treating values beyond either end as zero."""
    length = max(len(reference), len(estimate))
    return sum(
        abs((reference[n] if n < len(reference) else 0.0)
            - (estimate[n] if n < len(estimate) else 0.0))
        for n in range(length)
    )


def read_mono_pcm16_wav(path: str | Path) -> WavAudio:
    """Read an uncompressed mono 16-bit PCM WAV without changing the source."""
    with wave.open(str(path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        frame_count = wav_file.getnframes()
        compression = wav_file.getcomptype()
        raw_samples = wav_file.readframes(frame_count)

    if compression != "NONE":
        raise ValueError("Only uncompressed PCM WAV files are supported")
    if channels != 1:
        raise ValueError("The supplied audio must be mono")
    if sample_width != 2:
        raise ValueError("The supplied audio must use 16-bit samples")
    if len(raw_samples) != frame_count * channels * sample_width:
        raise ValueError("WAV sample data is shorter than its frame count")

    samples = struct.unpack(f"<{frame_count}h", raw_samples)
    return WavAudio(
        sample_rate=sample_rate,
        channels=channels,
        bits_per_sample=sample_width * 8,
        samples=samples,
    )


def load_q2_audio(path: str | Path) -> WavAudio:
    """Load Q2 audio and require the assignment's 8,820 Hz sample rate."""
    audio = read_mono_pcm16_wav(path)
    if audio.sample_rate != Q2_SAMPLE_RATE:
        raise ValueError(
            f"Q2 audio must use a {Q2_SAMPLE_RATE} Hz sample rate; "
            f"received {audio.sample_rate} Hz"
        )
    return audio


def first_audio_segment(audio: WavAudio, sample_count: int) -> tuple[int, ...]:
    """Return the first ``sample_count`` samples without resampling."""
    if sample_count <= 0:
        raise ValueError("sample_count must be positive")
    if sample_count > len(audio.samples):
        raise ValueError("The WAV does not contain the requested segment")
    return audio.samples[:sample_count]
