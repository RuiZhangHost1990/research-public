# TVT | Temporal–Variate Dual-Branch Transformer

## Description

This repository accompanies the paper entitled **"Risk-Aware Forecasting of Tunnel Deterioration Condition Using Temporal Transformers and Evidence-Adaptive Learning,"** which has been submitted for peer review.

At the current stage, only the implementation of the **Temporal–Variate Dual-Branch Transformer (TVT)** is open-sourced.

This package provides an independent reproduction of the **TVT** results reported in Table 4 and Table 8 of the December 19 version of the paper, as well as the **Base TVT** results (experimental configuration A0) reported in Table 9.

The task is to forecast the four-level condition state of a tunnel for the following year using historical observations available up to the forecasting origin.

Note that *TVT branch only* in Table 10 represents a branch-level comparison within the full fusion model and follows a different training procedure.

---

## Quick Start

Run all commands from the directory containing this README file.

The `check` command requires only the Python standard library. Model execution requires NumPy and PyTorch. The annual datasets, feature layouts, and all 15 model checkpoints are included in this package.

The following CPU configuration can be installed in an independent Conda environment.

### 1. Create the environment

```bash
conda create -n tunnel-tvt python=3.8.19 pip=24.0 -y
conda activate tunnel-tvt

python -m pip install numpy==1.24.3
python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cpu
```

### 2. Verify the package

```bash
python -B TVT/run.py check
```

### 3. Run inference for all three years

```bash
python -B TVT/run.py infer --output runs/paper
```

By default, inference runs independently on the CPU using five checkpoints for each year. The predicted class probabilities from the five checkpoints are averaged first, and the final predicted class is determined by selecting the class with the highest averaged probability.

The output directory contains:

- `runs/paper/metrics.csv`: Summary of evaluation metrics across the three forecasting years.
- `runs/paper/2024/predictions.csv`: Individual prediction records for 2024.
- Corresponding prediction files for 2023 and 2025.

Each annual prediction file includes:

- Tunnel identifier.
- Previous valid condition grade.
- Fallback indicator.
- Predicted condition grade.
- Four class probabilities.
- Three transition-direction probabilities.

The transition-direction prediction head uses the following order:

1. Improvement.
2. Stable condition.
3. Deterioration.

The four-class grade accuracy reported in the paper is calculated using the four-class probability predictions.

Each execution writes results to a new output directory. When running the program multiple times, specify a different `--output` path to avoid conflicts.

---

## Predicting 2024 Without Accessing Target-Year Labels

To generate predictions for 2024 without reading the corresponding target-year labels, run:

```bash
python -B TVT/run.py infer --years 2024 --predict-only --output runs/forecast_2024
```

Removing `--predict-only` enables metric calculation after the predictions have been saved.

The supported forecasting years are:

- 2023
- 2024
- 2025

Each year is evaluated on 412 records.

Among these records:

- 407 records are processed through TVT inference.
- The remaining 5 records retain their most recent valid condition grades according to the fallback rules specified in the paper.

All 412 records are included in the evaluation.

Each forecasting year uses its own feature layout to prevent checkpoints from different years from being mixed.

---

## Results Verification

The reproduced results are summarized below.

| Year | Training Samples | Correct Predictions | Overall Accuracy | Macro-F1 | Correct Predictions for Grade Changes | False Alarms on Stable Samples |
|---|---:|---:|---:|---:|---:|---:|
| 2023 | 1,626 | 342 / 412 | 83.01% | 76.47% | 8 | 43 |
| 2024 | 2,033 | 325 / 412 | 78.88% | 72.73% | 9 | 18 |
| 2025 | 2,440 | 358 / 412 | 86.89% | 85.41% | 3 | 32 |

---

## Repository Structure and Checkpoint Provenance

The main implementation and experimental resources are organized as follows.

### Core implementation

- [`TVT/model.py`](TVT/model.py): Defines the variable-correlation encoder, explicit temporal-change encoder, static-context encoder, feature fusion module, condition-grade and transition-direction prediction heads, and training losses.

- [`TVT/engine.py`](TVT/engine.py): Implements the A0 training and inference procedures, including the fallback rules.

- [`TVT/checkpoints.py`](TVT/checkpoints.py): Verifies the forecasting year, experiment identifier, random seed, training epochs, and configuration before strictly loading the model state dictionaries.

### Data and checkpoints

- [`TVT/data/`](TVT/data/): Contains the processed annual training and prediction inputs, feature layouts, and independent evaluation labels. Training labels are restricted to observations available up to the year preceding each forecasting year. This standalone package starts execution directly from the annual input tensors.

- [`TVT-checkpoint/index.csv`](TVT-checkpoint/index.csv): Lists the file paths and SHA-256 checksums of all 15 model checkpoints. Each year contains five `.pt` checkpoint files, each accompanied by a corresponding training-record `.json` file with the same filename. **Please retain each checkpoint and its corresponding training record as a pair.**

- [`TVT/sha256.json`](TVT/sha256.json): Records the checksums of the released files, excluding the checksum manifest itself. Use the `check` command to verify file integrity.

### Checkpoint verification

The original A0 experiments archived prediction probabilities. The currently released checkpoints were retrained using the original annual datasets, configurations, and random seeds, and subsequently checked against the archived probabilities.

These checkpoints are marked as `refit_verified` and are directly copied into this package after verification.

When extracting A0 from the complete project, shared configuration fields were retained to ensure compatibility with the checkpoint-loading mechanism.

The following settings apply:

- `use_rhal=False`.
- All sample weights are fixed at 1.
- All three task weights are fixed at 1.

Inference does not require TabICLv2, RHAL weighting, or RCEAL fusion parameters.

---

## Training and Checkpoint Reloading

The reconstructed environment for the paper's A0 experiments is:

| Component | Configuration |
|---|---|
| Operating System | Linux x86-64 |
| GPU | NVIDIA A100-SXM4-80GB |
| Python | 3.10.20 |
| PyTorch | 2.2.0 |
| CUDA | 12.1 |
| NumPy | 1.24.3 |

A host system with compatible NVIDIA drivers can use the following commands.

### 1. Create the GPU environment

```bash
conda create -n tunnel-tvt-gpu -c pytorch -c nvidia -c defaults python=3.10.20 numpy=1.24.3 pytorch=2.2.0 pytorch-cuda=12.1 -y

conda activate tunnel-tvt-gpu
```

### 2. Train the TVT model

```bash
python -B TVT/run.py train --device cuda --output runs/trained
```

### 3. Reload the trained checkpoints and perform inference

```bash
python -B TVT/run.py infer --device cuda --weights runs/trained --output runs/reloaded
```

The `--years 2024` argument can also be specified to restrict training and inference to 2024.

Retrained checkpoints are saved separately in the specified output directory, preserving the original checkpoints distributed with this package.

Please note that differences in hardware and numerical libraries may lead to variations in retraining results.

### Model Hyperparameters

The main hyperparameter settings are summarized below.

| Hyperparameter | Value |
|---|---|
| Hidden Dimension | 32 |
| Number of Attention Heads | 4 |
| Number of Encoder Layers | 1 |
| Feedforward Dimension | 96 |
| Dropout | 0.10 |
| Ordinal Loss Coefficient | 0.25 |
| Optimizer | AdamW |
| Learning Rate | 0.0008 |
| Weight Decay | 0.0001 |
| Batch Size | 64 |
| Training Epochs | 10 |
| Gradient Clipping Threshold | 1.0 |
| Random Seeds | 20260923, 20260924, 20260925, 20260926, 20260927 |

---

## Reproducibility Notes

1. The released package provides the standalone TVT implementation and the associated annual data, feature layouts, and 15 verified model checkpoints.

2. The standalone inference workflow does not require the full TVT–RCEAL fusion framework or the associated auxiliary models.

3. The five checkpoints for each forecasting year are evaluated independently, and their class probabilities are averaged before the final prediction is generated.

4. The fallback procedure is applied to the five records that do not undergo TVT inference, following the rules specified in the paper.

5. The `check` command can be used to verify the integrity of the released files before running the experiments.

6. To ensure file-integrity verification remains valid across different operating systems, **retain the `.gitattributes` files in both subdirectories when adding the complete package to a Git repository.** These files prevent line-ending conversion from affecting checksum verification.

---

**Model:** Temporal–Variate Dual-Branch Transformer (TVT)  
**Experimental Configuration:** Base TVT (A0)  
**Forecasting Years:** 2023, 2024, 2025  
**Prediction Task:** Four-level annual tunnel condition forecasting  
**Release Scope:** Standalone TVT implementation and verified checkpoints
