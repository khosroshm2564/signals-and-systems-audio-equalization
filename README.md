# Discrete-Time Signal Processing and Audio Equalization

A Python implementation of discrete-time LTI channel modeling, inverse-system design, FIR equalization, and audio signal recovery.

This project was developed for a Signals and Systems university course. It combines mathematical analysis, numerical implementation, automated testing, and visualization.

## Project Overview

The project covers two signal-processing problems:

- **Question 1 — Discrete-Time Channel Inversion:** Analyze a discrete-time LTI channel, derive its exact inverse impulse response, approximate the inverse using finite impulse response (FIR) filters, and evaluate equalization performance.
- **Question 2 — Audio Transmission and Recovery:** Model an audio transmission channel, construct inverse equalizers with different FIR lengths, process the complete signal, and evaluate the recovered output.

## Mathematical Models

### 1. Discrete-Time Channel

The first channel is defined as:

\[
h[n] = \delta[n] + 0.5\delta[n-3]
\]

Its causal inverse is:

\[
h^{-1}[n] = \sum_{m=0}^{\infty}(-0.5)^m\delta[n-3m]
\]

The project evaluates the inverse response and its finite approximations, including their residual errors after convolution with the original channel.

### 2. Audio Transmission Channel

The second channel is modeled using three delayed components:

| Delay (samples) | Coefficient |
|---:|---:|
| 0 | 0.9 |
| 3528 | 0.75 |
| 8820 | 0.2 |

The sampling frequency is **8,820 Hz**.

The inverse equalizer is implemented and evaluated using FIR approximations with 40 and 80 nonzero coefficients. The implementation also examines full convolution lengths and the resulting audio tails.

## Features

- Causal LTI filtering
- Exact inverse impulse-response generation
- FIR inverse approximation
- Linear convolution
- Rectangular pulse equalization
- Mono PCM16 WAV input validation
- Audio channel simulation and recovery
- Playback-only PCM16 scaling
- MAE, RMSE, and maximum absolute error metrics
- Matplotlib visualizations
- CSV evaluation reports
- Automated unit tests

## Repository Structure

```text
Signals_and_Systems_Project/
├── outputs/
│   ├── *.png
│   └── *.csv
├── tests/
│   ├── test_signals_project.py
│   └── test_stage_c2.py
├── report.md
├── report.pdf
├── requirements.txt
├── signals_project.py
├── run_stage_c2.py
├── .gitignore
└── README.md
```

Generated WAV files are excluded from version control. The repository retains the source code, plots, CSV metrics, and written reports.

## Requirements

- Python 3.13 (tested)
- NumPy 2.5.5
- Matplotlib 3.11.2

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Running the Project

### Question 1

The first question's mathematical functions and signal-processing routines are implemented in `signals_project.py`.

### Question 2 and Stage C2

The full audio-processing pipeline is implemented in `run_stage_c2.py`.

The runner expects the following input file in the project root:

```text
MohsenChavoshi_MonoTrack.wav
```

The input must be a mono, 16-bit PCM WAV file sampled at **8,820 Hz**.

The original audio file is not included in this repository. Use an audio file that you have the right to process, and place it in the project root using the expected filename.

Run the pipeline:

```bash
python run_stage_c2.py
```

Generated plots, WAV outputs, and evaluation metrics are written to the `outputs/` directory.

## Running Tests

The test suite uses synthetic audio fixtures and does not require the original audio file or the university assignment PDF.

Run all tests:

```bash
python -m unittest discover -s tests -v
```

The test suite validates:

- Inverse-system mathematics
- FIR coefficient structure and lengths
- Convolution behavior
- Audio input validation
- PCM16 export behavior
- Plot generation
- Output audio metadata and frame counts
- CSV evaluation metrics
- Input-file integrity during processing

**Latest local validation:** 14 tests passed using Python 3.13.

## Evaluation Metrics

The audio recovery stage reports:

- **MAE:** Mean Absolute Error
- **RMSE:** Root Mean Square Error
- **Maximum Absolute Error:** Largest absolute sample-wise difference

The metrics are calculated over a zero-delay-aligned reference interval. FIR equalizers with 40 and 80 nonzero coefficients are evaluated separately.

## Documentation

- [`report.md`](report.md) — Detailed Persian technical report.
- [`report.pdf`](report.pdf) — PDF version of the report.

## Notes

- The original audio and university assignment PDF are intentionally excluded.
- Generated WAV files are excluded from Git to avoid distributing audio data.
- The automated tests are self-contained and use synthetic input data.
- The project focuses on classical digital signal processing concepts rather than machine-learning methods.

## License

No license has been specified yet. All rights to third-party audio and assignment materials remain with their respective owners.
