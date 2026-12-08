"""Focused tests for Stage C2 plotting, export, and evaluation helpers."""

import csv
import hashlib
from pathlib import Path
import struct
import tempfile
import unittest
import wave
from unittest.mock import patch

from PIL import Image

import run_stage_c2 as stage_c2


def create_test_wav(path: Path, sample_count: int = 136983) -> None:
    samples = tuple((index % 2001) - 1000 for index in range(sample_count))
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(8820)
        output.writeframes(struct.pack(f"<{sample_count}h", *samples))


class StageC2Tests(unittest.TestCase):
    def test_quality_metrics_use_zero_delay_reference_interval(self) -> None:
        mae, rmse, maximum_error = stage_c2.quality_metrics(
            [1, -1, 2], [0.0, 1.0, 3.0, 10_000.0]
        )
        self.assertAlmostEqual(mae, 4 / 3)
        self.assertAlmostEqual(rmse, 2 ** 0.5)
        self.assertEqual(maximum_error, 2.0)

    def test_pcm16_export_scaling_is_playback_only(self) -> None:
        samples = [0.0, 32767.0, -65536.0]
        original_samples = samples.copy()
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "scaled.wav"
            scale = stage_c2.write_pcm16_wav(output_path, samples, 8820)

            self.assertEqual(scale, 0.5)
            self.assertEqual(samples, original_samples)
            with wave.open(str(output_path), "rb") as exported:
                self.assertEqual(exported.getnchannels(), 1)
                self.assertEqual(exported.getsampwidth(), 2)
                self.assertEqual(exported.getframerate(), 8820)
                self.assertEqual(exported.getnframes(), 3)
                self.assertEqual(exported.readframes(3), b"\x00\x00\x00\x40\x00\x80")

    def test_stage_outputs_and_full_audio_tails(self) -> None:
        expected_files = {
            "q1_inverse_responses.png",
            "q1_channel_inverse_residuals.png",
            "q1_pulse_equalization.png",
            "q2_full_waveforms.png",
            "q2_recovery_15s_comparison.png",
            "original_input_15s.wav",
            "channel_output.wav",
            "recovered_40_nonzero_taps.wav",
            "recovered_80_nonzero_taps.wav",
            "q2_quality_metrics.csv",
        }
        expected_frames = {
            "original_input_15s.wav": 132300,
            "channel_output.wav": 141120,
            "recovered_40_nonzero_taps.wav": 213444,
            "recovered_80_nonzero_taps.wav": 284004,
        }

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_path = root / "test_input.wav"
            output_dir = root / "outputs"

            create_test_wav(input_path)
            original_hash = hashlib.sha256(input_path.read_bytes()).hexdigest()

            with patch.object(stage_c2, "INPUT_WAV", input_path):
                stage_c2.run_stage_c2(output_dir)

            self.assertEqual(
                {path.name for path in output_dir.iterdir()}, expected_files
            )

            for name in expected_files:
                output_path = output_dir / name
                self.assertGreater(output_path.stat().st_size, 0)
                if output_path.suffix == ".png":
                    with Image.open(output_path) as image:
                        image.verify()

            for name, frame_count in expected_frames.items():
                with wave.open(str(output_dir / name), "rb") as exported:
                    self.assertEqual(exported.getnchannels(), 1)
                    self.assertEqual(exported.getsampwidth(), 2)
                    self.assertEqual(exported.getframerate(), 8820)
                    self.assertEqual(exported.getnframes(), frame_count)

            with (output_dir / "q2_quality_metrics.csv").open(
                newline="", encoding="utf-8"
            ) as metrics_file:
                rows = list(csv.DictReader(metrics_file))

            self.assertEqual(
                [row["fir_nonzero_coefficients"] for row in rows], ["40", "80"]
            )
            self.assertEqual(
                [row["last_nonzero_fir_index"] for row in rows],
                ["72324", "142884"],
            )
            self.assertTrue(
                all(
                    row["comparison_interval"]
                    == "samples 0 through 132299; zero-delay aligned"
                    for row in rows
                )
            )
            self.assertEqual(
                [row["original_samples"] for row in rows], ["132300", "132300"]
            )
            self.assertEqual(
                [row["channel_output_samples"] for row in rows],
                ["141120", "141120"],
            )
            self.assertEqual(
                [row["recovered_output_samples"] for row in rows],
                ["213444", "284004"],
            )
            self.assertTrue(
                all(
                    float(row["original_wav_scale_playback_only"]) == 1.0
                    for row in rows
                )
            )

            self.assertEqual(
                hashlib.sha256(input_path.read_bytes()).hexdigest(), original_hash
            )


if __name__ == "__main__":
    unittest.main()
