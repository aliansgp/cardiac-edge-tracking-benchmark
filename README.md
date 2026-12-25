# Cardiac Border Excursion Tracking Benchmark

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aliansgp/cardiac-edge-tracking-benchmark/blob/main/notebooks/CAMUS_Benchmark_Colab.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Data Ethics](https://img.shields.io/badge/Patient_Data-None_Committed-0F766E.svg)](#data-ethics--open-datasets)
[![CAMUS License](https://img.shields.io/badge/CAMUS_Data-CC_BY--NC--SA_4.0-6366F1.svg)](#data-ethics--open-datasets)

Lightweight, CPU-real-time **point-level cardiac border excursion tracking** (digital roentgenkymography / virtual M-mode) benchmarked on **real human `CAMUS` echocardiography sequences (`CC BY-NC-SA 4.0`)** and an ethics-free beating-heart phantom.

> **Clinical Motivation:** During closed-chest interventional cardiac procedures, developing **cardiac tamponade** dampens lateral cardiac border pulsations on **fluoroscopy (10–30 fps X-ray)** *before* blood pressure drops or ECG rhythm changes. Rather than extracting global bounding boxes, this framework lets a clinician track selected wall probes ("floating balls") over consecutive cardiac cycles, plot each probe's radial displacement waveform `d(t)`, and flag sudden **pulsation dampening / hypokinesis** (e.g., `±30 px → ±24 px`). *(Note: pericardial rupture refers to a structural tear; acute fluid/pressure buildup restricting border excursion is cardiac tamponade.)*

---

## How a Single Floating Ball Tracks a Moving Edge

Intuitively, each probe behaves like a **spring-loaded joystick** riding on the cardiac border: it samples a circular ring around its center, classifies points as **inside (`1`, green)** vs. **outside (`0`, red)**, finds the **angular transition points (gold)**, and deflects its center toward their midpoint (blue arrow)—continuously tracing the oscillating boundary waveform `x(t)`:

![Single Floating-Ball Mechanism](docs/figures/floating_ball_mechanism.gif)

---

## 1. Real Human Data: `CAMUS` 4CH Benchmark (7 Patients, 139 Frames)

Evaluated on real beating-heart 4-chamber sequences from [`zeahub/camus`](https://huggingface.co/datasets/zeahub/camus) (`patient0001`–`patient0007`, covering *Good*, *Medium*, and *Poor* image qualities). Because `CAMUS` half-sequences only annotate frames `0` and `T−1` (ED/ES), raw-echo trackers receive **only frame-0 initialization** and track **blindly** across all intermediate unannotated frames before scoring against the cardiologist `LV_endo` mask on frame `T−1`.

| Method | Dice (mean ± std) | IoU | HD95 (px) | ASSD (px) | CLE (px) | CPU FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `findContours` *(oracle GT mask)* | `0.991 ± 0.001` | `0.982` | `2.22 ± 0.27` | `0.64` | `0.21` | `2704.4` |
| `FloatingBall` *(oracle GT mask, 1-step)* | `0.778 ± 0.074` | `0.643` | `35.89 ± 10.48` | `18.03` | `15.00` | `1150.8` |
| `RadialGradientBall` *(raw echo, blind)* | `0.814 ± 0.068` | `0.692` | `32.17 ± 10.01` | `14.18` | `14.71` | **`629.0`** |
| `ActiveContour` / Snakes *(raw echo, blind)* | `0.821 ± 0.057` | `0.700` | `30.96 ± 11.54` | `13.90` | `14.26` | `24.2` |
| **`Lucas-Kanade Flow` *(raw echo, blind)*** | **`0.920 ± 0.028`** | **`0.853`** | **`14.90 ± 7.29`** | **`5.69`** | **`4.91`** | `325.1` |

![Real CAMUS Tracking Demo](docs/figures/camus_real_tracking_demo.gif)

<table>
  <tr>
    <td width="50%"><img src="docs/figures/camus_real_comparison.png" alt="Real CAMUS Comparison" /></td>
    <td width="50%"><img src="docs/figures/camus_wall_excursion.png" alt="Real CAMUS Wall Excursion" /></td>
  </tr>
</table>

### Key Real-Data Findings
- **Speed vs. Snakes:** `RadialGradientBall` matches `ActiveContour / Snakes` (`0.814` vs `0.821` Dice, `32.17` vs `30.96 px` HD95) at **26× higher CPU FPS (`629.0` vs `24.2`)**.
- **Best blind baseline:** **`Lucas-Kanade Flow`** leads blind ED→ES tracking (`0.920 ± 0.028` Dice, `14.90 px` HD95) because 2D optical flow leverages full speckle texture rather than a single 1D radial gradient.
- **Limitation of original binary `FloatingBall`:** With a fixed `10 px` radius, a single step cannot bridge large systolic contraction without intermediate frames or iterative updates.

---

## 2. Clinical Demo: Wall-Oscillation Amplitude Drop Alert

On a 120-frame phantom sequence with **constant heart rate** (20 frames/cycle) and a simulated damping event at `t=60`, the mask-free `RadialGradientBall` tracker monitors 3 selected wall probes and flags a **−34.8% peak-to-peak excursion drop** (`23.22 px → 15.13 px`) crossing the `−20%` alert threshold:

![Wall Oscillation Alert](docs/figures/wall_oscillation_alert.png)

<details>
<summary><b>Synthetic Phantom Baseline Table (60 Frames, Clean vs. Degraded/Occluded Masks)</b></summary>
<br/>

| Method | Dice | IoU | HD95 (px) | ASSD (px) | CLE (px) | CPU FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `findContours` (clean mask) | **0.993** | **0.987** | **1.00** | **0.37** | **0.09** | **1036.8** |
| `findContours` (noisy/occluded mask) | 0.951 | 0.921 | 7.01 | 2.14 | 2.63 | 984.1 |
| `FloatingBall` (clean mask) | 0.989 | 0.978 | 1.48 | 0.59 | 0.21 | 803.1 |
| `FloatingBall + EMA` (noisy/occluded mask) | 0.947 | 0.905 | **6.25** | 2.50 | **2.28** | 788.7 |
| `RadialGradientBall` (raw grayscale) | 0.946 | 0.898 | **4.06** | 2.70 | **0.55** | 694.6 |
| `ActiveContour` / Snakes (raw grayscale) | 0.854 | 0.761 | 26.20 | 6.72 | 4.90 | 100.1 |
| `Lucas-Kanade Flow` (raw grayscale) | **0.988** | **0.976** | **1.25** | **0.62** | **0.17** | 737.1 |

![Benchmark Comparison](docs/figures/benchmark_comparison.png)

![Phantom Tracking Demo](docs/figures/phantom_tracking_demo.gif)

- On **clean binary masks**, `cv2.findContours` wins in both accuracy and speed.
- On **noisy/occluded masks**, `FloatingBall + EMA` lowers **HD95** (`6.25` vs `7.01 px`) and **CLE** (`2.28` vs `2.63 px`).

</details>

---

## Methods

| Method | Input | Summary |
| :--- | :--- | :--- |
| `findContours` | Binary mask | Direct OpenCV Suzuki–Abe contour baseline |
| `FloatingBall` / `+ EMA` | Binary / degraded mask | Vectorized circular edge probes (`on_edge`, `outside`, `inside`) + optional EMA & drift fallback |
| `RadialGradientBall` | **Raw grayscale** | Mask-free radial gradient search with Gaussian prior & Laplacian neighbor smoothing |
| `ActiveContour` (Snakes) | **Raw grayscale** | `skimage.segmentation.active_contour` (periodic boundary, `[0, 255]` scaling) |
| `Lucas-Kanade Flow` | **Raw grayscale** | `cv2.calcOpticalFlowPyrLK` pyramidal optical flow |

---

## Quickstart

```bash
pip install -r requirements.txt
pytest -q                                  # unit smoke tests
python -m benchmarks.mechanism_demo        # single floating-ball intuition GIF
python -m benchmarks.run_benchmark         # synthetic phantom benchmark + GIF
python -m benchmarks.damping_demo          # wall-oscillation amplitude-drop alert

# Download open-access CAMUS subset to data/camus/ (gitignored) and run:
python -c "from src.camus_loader import download_camus_subset; download_camus_subset('data/camus', max_patients=7)"
python -m benchmarks.run_camus_real        # real CAMUS 4CH blind ED->ES benchmark
```

---

## Repository Structure

```text
├── src/
│   ├── tracker.py          # FloatingBallTracker & RadialGradientEdgeTracker
│   ├── baselines.py        # findContours, ActiveContour (Snakes), Lucas-Kanade Flow
│   ├── metrics.py          # Dice, IoU, HD95, ASSD, CLE
│   ├── phantom.py          # Synthetic beating-heart phantom (noise, shadow, dropout)
│   └── camus_loader.py     # Runtime Hugging Face downloader (data/ is gitignored)
├── benchmarks/
│   ├── mechanism_demo.py   # Single floating-ball moving-edge intuition GIF
│   ├── run_camus_real.py   # Real CAMUS 4CH blind ED->ES evaluation
│   ├── damping_demo.py     # Regional wall-excursion damping & alert plot
│   └── run_benchmark.py    # Phantom clean/occluded/raw-grayscale benchmark
├── notebooks/
│   └── CAMUS_Benchmark_Colab.ipynb
├── tests/
│   └── test_tracker.py
└── docs/figures/           # Generated plots & tracking GIFs
```

---

## Data Ethics & Open Datasets

The original 2024 cardiac X-ray project used real clinical patient data under **Dr. Hamed Azarnoush** and **Dr. Majid Haghjoo** and cannot be redistributed publicly due to patient privacy and ethics restrictions. **This standalone December 2026 repository is an improved, reproducible re-implementation and benchmark** that commits zero private patient files (`data/`, `*.hdf5`, `*.mp4`, `*.mat` are gitignored).

- **Echocardiography (used here):** [`CAMUS`](https://huggingface.co/datasets/zeahub/camus) (`CC BY-NC-SA 4.0`). Cite: *Leclerc et al., IEEE TMI, 2019.*
- **X-Ray Fluoroscopy / Cine-Angiography (10–30 fps):** No large public dataset currently provides labeled *intra-procedural cardiac tamponade* videos. Closest open multi-frame X-ray options: **`CADICA`** (*Mendeley Data*), **`XACV / DeNVeR`** (*GitHub*), and **`ARCADE / CARDIAG`** (*Zenodo / Kaggle*).

---

## Attribution

This repository is an improved standalone version of the original 2024 cardiac X-ray pilot conducted with **Dr. Hamed Azarnoush** and **Dr. Majid Haghjoo** (not published due to patient confidentiality). The vectorized implementation, mask-free radial-gradient variant, fair baselines, damping-alert demo, and real `CAMUS` evaluation were developed by **Seyed Ali Abdollahian** (`@aliansgp`).
