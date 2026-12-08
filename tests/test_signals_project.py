"""Independent checks for the assignment's mathematical core."""

from fractions import Fraction
from itertools import islice
from pathlib import Path
import struct
import tempfile
import unittest
import wave

import signals_project as project


def create_test_wav(path: Path, sample_count: int = 136983) -> tuple[int, ...]:
    samples = tuple((index % 2001) - 1000 for index in range(sample_count))
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(8820)
        output.writeframes(struct.pack(f"<{sample_count}h", *samples))
    return samples


class Q1Tests(unittest.TestCase):
    def test_inverse_recurrence_and_initial_coefficients(self) -> None:
        response = list(islice(project.inverse_impulse_response(project.Q1_CHANNEL_TAPS), 10))
        self.assertEqual(
            response,
            [1.0, 0.0, 0.0, -0.5, 0.0, 0.0, 0.25, 0.0, 0.0, -0.125],
        )

    def test_magnitude_fir_counts_and_final_indices(self) -> None:
        fir_01 = project.inverse_fir_by_magnitude(project.Q1_CHANNEL_TAPS, 0.1)
        fir_001 = project.inverse_fir_by_magnitude(project.Q1_CHANNEL_TAPS, 0.01)

        self.assertEqual(len(fir_01), 4)
        self.assertEqual(fir_01[-1][0], 9)
        self.assertEqual([index for index, _ in fir_01], [0, 3, 6, 9])
        self.assertEqual(len(fir_001), 7)
        self.assertEqual(fir_001[-1][0], 18)
        self.assertEqual([index for index, _ in fir_001], list(range(0, 19, 3)))

    def test_channel_inverse_residual_impulses(self) -> None:
        channel = project.impulse_response(project.Q1_CHANNEL_TAPS)
        cases = (
            (0.1, 13, 12, -0.0625),
            (0.01, 22, 21, 0.0078125),
        )
        for epsilon, expected_length, residual_index, residual_value in cases:
            with self.subTest(epsilon=epsilon):
                fir = project.inverse_fir_by_magnitude(project.Q1_CHANNEL_TAPS, epsilon)
                actual = project.linear_convolve(channel, fir)
                expected = [0.0] * expected_length
                expected[0] = 1.0
                expected[residual_index] = residual_value
                self.assertEqual(actual, expected)

    def test_rectangular_pulse_channel_output_and_equalization_errors(self) -> None:
        pulse = project.rectangular_pulse(10)
        channel_output = project.linear_convolve(pulse, project.Q1_CHANNEL_TAPS)
        expected_channel_output = [1.0] * 3 + [1.5] * 7 + [0.5] * 3
        self.assertEqual(channel_output, expected_channel_output)

        fir_01 = project.inverse_fir_by_magnitude(project.Q1_CHANNEL_TAPS, 0.1)
        fir_001 = project.inverse_fir_by_magnitude(project.Q1_CHANNEL_TAPS, 0.01)
        equalized_01 = project.linear_convolve(channel_output, fir_01)
        equalized_001 = project.linear_convolve(channel_output, fir_001)

        expected_01 = [1.0] * 10 + [0.0] * 2 + [-0.0625] * 10
        expected_001 = [1.0] * 10 + [0.0] * 11 + [0.0078125] * 10
        self.assertEqual(equalized_01, expected_01)
        self.assertEqual(equalized_001, expected_001)
        self.assertEqual(project.absolute_error_sum(pulse, equalized_01), 0.625)
        self.assertEqual(project.absolute_error_sum(pulse, equalized_001), 0.078125)


class Q2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary_directory = tempfile.TemporaryDirectory()
        cls.wav_path = Path(cls.temporary_directory.name) / "test_input.wav"
        create_test_wav(cls.wav_path)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary_directory.cleanup()

    def test_wav_metadata_and_exact_segment(self) -> None:
        with wave.open(str(self.wav_path), "rb") as source:
            expected_metadata = (
                source.getnchannels(),
                source.getsampwidth() * 8,
                source.getframerate(),
                source.getnframes(),
            )
            raw_samples = source.readframes(source.getnframes())
        expected_samples = struct.unpack(f"<{expected_metadata[3]}h", raw_samples)

        audio = project.load_q2_audio(self.wav_path)
        self.assertEqual(
            (audio.channels, audio.bits_per_sample, audio.sample_rate, len(audio.samples)),
            expected_metadata,
        )
        self.assertEqual(audio.sample_rate, 8820)
        self.assertEqual(audio.channels, 1)
        self.assertEqual(audio.bits_per_sample, 16)
        self.assertEqual(len(audio.samples), 136983)
        self.assertEqual(audio.samples, expected_samples)

        segment = project.first_audio_segment(audio, project.Q2_SEGMENT_SAMPLES)
        self.assertEqual(len(segment), 132300)
        self.assertEqual(segment, expected_samples[:132300])

    def test_q2_loader_rejects_mismatched_sample_rate(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            mismatched_path = Path(temporary_directory) / "mismatched_rate.wav"
            with wave.open(str(mismatched_path), "wb") as mismatched_wav:
                mismatched_wav.setnchannels(1)
                mismatched_wav.setsampwidth(2)
                mismatched_wav.setframerate(8000)
                mismatched_wav.writeframes(struct.pack("<3h", 1, -2, 3))

            # The general reader remains independent of the Q2-specific rate.
            self.assertEqual(project.read_mono_pcm16_wav(mismatched_path).sample_rate, 8000)
            with self.assertRaisesRegex(ValueError, "Q2 audio must use a 8820 Hz sample rate"):
                project.load_q2_audio(mismatched_path)

    def test_channel_taps_and_full_convolution_length(self) -> None:
        self.assertEqual(project.Q2_SAMPLE_RATE, 8820)
        self.assertEqual(project.Q2_FIRST_DELAY, 3528)
        self.assertEqual(project.Q2_SECOND_DELAY, 8820)
        self.assertEqual(
            project.Q2_CHANNEL_TAPS,
            ((0, 0.9), (3528, 0.75), (8820, 0.2)),
        )

        impulse_output = project.linear_convolve([1.0], project.Q2_CHANNEL_TAPS)
        self.assertEqual(len(impulse_output), 8821)
        self.assertEqual(impulse_output[0], 0.9)
        self.assertEqual(impulse_output[3528], 0.75)
        self.assertEqual(impulse_output[8820], 0.2)
        self.assertEqual(sum(value != 0.0 for value in impulse_output), 3)

        segment = project.first_audio_segment(
            project.load_q2_audio(self.wav_path), project.Q2_SEGMENT_SAMPLES
        )
        received = project.linear_convolve(segment, project.Q2_CHANNEL_TAPS)
        self.assertEqual(len(received), 132300 + 8820)
        for n in (0, 3528, 8820, 132299, 135828, 141119):
            expected = 0.0
            if n < len(segment):
                expected += 0.9 * segment[n]
            if 0 <= n - 3528 < len(segment):
                expected += 0.75 * segment[n - 3528]
            if 0 <= n - 8820 < len(segment):
                expected += 0.2 * segment[n - 8820]
            self.assertEqual(received[n], expected)

    def test_inverse_initial_conditions_and_first_taps(self) -> None:
        response = list(islice(project.inverse_impulse_response(project.Q2_CHANNEL_TAPS), 8821))
        self.assertEqual(response[0], 1.0 / 0.9)
        self.assertTrue(all(value == 0.0 for value in response[1:3528]))
        self.assertAlmostEqual(response[3528], -25.0 / 27.0, places=15)
        self.assertTrue(all(response[n] == 0.0 for n in range(3529, 8820) if n != 7056))
        self.assertAlmostEqual(response[7056], 125.0 / 162.0, places=15)
        self.assertAlmostEqual(response[8820], -20.0 / 81.0, places=15)

    def test_structural_zeros_and_nonzero_fir_endpoints(self) -> None:
        exact_lattice = [Fraction(0) for _ in range(82)]
        exact_lattice[0] = Fraction(1)
        for j in range(1, len(exact_lattice)):
            previous_2 = exact_lattice[j - 2] if j >= 2 else Fraction(0)
            previous_5 = exact_lattice[j - 5] if j >= 5 else Fraction(0)
            exact_lattice[j] = -Fraction(5, 6) * previous_2 - Fraction(2, 9) * previous_5

        self.assertEqual([j for j, value in enumerate(exact_lattice) if value == 0], [1, 3])
        expected_lattice_indices = [0, 2] + list(range(4, 82))
        fir_40 = project.inverse_fir_by_nonzero_count(project.Q2_CHANNEL_TAPS, 40)
        fir_80 = project.inverse_fir_by_nonzero_count(project.Q2_CHANNEL_TAPS, 80)

        self.assertEqual(len(fir_40), 40)
        self.assertEqual(len(fir_80), 80)
        self.assertEqual([index for index, _ in fir_40],
                         [1764 * j for j in expected_lattice_indices[:40]])
        self.assertEqual([index for index, _ in fir_80],
                         [1764 * j for j in expected_lattice_indices[:80]])
        self.assertEqual(fir_40[-1][0], 72324)
        self.assertEqual(fir_80[-1][0], 142884)

        dense_prefix = list(islice(project.inverse_impulse_response(project.Q2_CHANNEL_TAPS), 142885))
        self.assertTrue(all(value == 0.0 for n, value in enumerate(dense_prefix)
                            if n % 1764 != 0))
        self.assertEqual(dense_prefix[1764], 0.0)
        self.assertEqual(dense_prefix[5292], 0.0)

        for fir, indices in ((fir_40, expected_lattice_indices[:40]),
                             (fir_80, expected_lattice_indices[:80])):
            for (sample_index, coefficient), j in zip(fir, indices):
                expected_coefficient = float(exact_lattice[j] * Fraction(10, 9))
                self.assertAlmostEqual(coefficient, expected_coefficient, places=14)
                self.assertNotEqual(coefficient, 0.0)
                self.assertEqual(sample_index, 1764 * j)

    def test_full_q2_equalization_output_lengths(self) -> None:
        segment = project.first_audio_segment(
            project.load_q2_audio(self.wav_path), project.Q2_SEGMENT_SAMPLES
        )
        received = project.linear_convolve(segment, project.Q2_CHANNEL_TAPS)
        fir_40 = project.inverse_fir_by_nonzero_count(project.Q2_CHANNEL_TAPS, 40)
        fir_80 = project.inverse_fir_by_nonzero_count(project.Q2_CHANNEL_TAPS, 80)

        recovered_40 = project.linear_convolve(received, fir_40)
        recovered_80 = project.linear_convolve(received, fir_80)
        self.assertEqual(len(received), 141120)
        self.assertEqual(len(recovered_40), 213444)
        self.assertEqual(len(recovered_80), 284004)

    def test_exact_iir_equalization_recovers_ideal_channel_output(self) -> None:
        original = [0.125 * ((n % 9) - 4) for n in range(5000)]
        received = [0.0] * (len(original) + project.Q2_SECOND_DELAY)
        for n, sample in enumerate(original):
            received[n] += 0.9 * sample
            received[n + project.Q2_FIRST_DELAY] += 0.75 * sample
            received[n + project.Q2_SECOND_DELAY] += 0.2 * sample

        recovered = list(project.causal_lti_filter(project.Q2_CHANNEL_TAPS, received))
        expected = original + [0.0] * project.Q2_SECOND_DELAY
        self.assertEqual(len(recovered), len(received))
        for actual, target in zip(recovered, expected):
            self.assertAlmostEqual(actual, target, delta=1e-12)


if __name__ == "__main__":
    unittest.main()
