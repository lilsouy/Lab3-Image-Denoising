
# Lab 3: Image Denoising with Real Smartphone Noise

## 1. Project Overview

This project compares three image denoising methods using real smartphone noise images from the SIDD sRGB dataset.

The evaluated methods are:
- Median Filtering
- Gaussian Filtering
- Non-Local Means (NLM)

The original noisy image is used as a baseline.

## 2. Dataset

The experiment uses paired noisy and clean reference images from SIDD.

- Development: 1,024 pairs from 32 scenes.
- Test: 1,280 pairs from 40 separate scenes.
- Total: 2,304 image pairs.

The dataset is split by scene to prevent scene overlap between development and test sets.

Dataset source:
https://abdokamel.github.io/sidd/index.html

## 3. Selected Parameters

| Method | Parameters |
|---|---|
| Median | Kernel size = 7 |
| Gaussian | Kernel size = 7, Sigma = 0 |
| NLM | h = 35 |

Parameters were selected using development data only.

## 4. Evaluation Metrics

- Peak Signal-to-Noise Ratio (PSNR)
- Structural Similarity Index (SSIM)
- Average processing time

## 5. Installation

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 6. Running the Experiment

Run the experiment from the project root:

```bash
python denoising_experiment.py
```

## 7. Output Files

- `outputs/results/`: Evaluation metrics, summary tables, selected parameters, and experiment configuration.
- `outputs/images/`: Visual comparison figures.
- `outputs/tuning/`: Parameter tuning results and tuning sample manifest.

## 8. Notes

The SIDD dataset must be downloaded and prepared separately before running the experiment. The required dataset files and split manifests must be available in their expected locations.
