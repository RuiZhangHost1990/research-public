# Risk-Aware Forecasting of Tunnel Deterioration Condition

This repository contains the research materials,
source code, and supplementary data for this study.
# Risk-Aware Forecasting of Tunnel Deterioration Condition Using Temporal Transformers and Evidence-Adaptive Learning

## Overview

This repository provides the experimental code, configurations, prepared inputs, model weights, prediction archives, and verification tools for reproducing the results presented in the paper:

**"Risk-Aware Forecasting of Tunnel Deterioration Condition Using Temporal Transformers and Evidence-Adaptive Learning."**

The proposed framework, **TVT–RCEAL**, is designed for forecasting annual tunnel deterioration conditions while accounting for the distinct characteristics of tunnels with stable and changing condition histories.

The repository provides a complete experimental delivery package, covering data preparation, model execution, baseline comparisons, ablation studies, diagnostic experiments, and result reproduction.

The implementation is organized to support three levels of reproducibility:

1. **Replay:** Reproduce the reported evaluation metrics, confidence intervals, ablation results, and figures from archived predictions without retraining models.
2. **Run-model:** Re-run the final TVT–RCEAL forecasting framework using the provided frozen model components and research inputs.
3. **Train:** Independently retrain the baseline models and ablation configurations using the provided training pipelines.

These three levels are designed to accommodate different computational resources and reproducibility requirements.

---

## 1. Main Model and Experimental Results

The primary forecasting model is **TVT–RCEAL**, with the final experimental configuration specified in:

`config/trial35.json`

The archived annual forecasting results are summarized below.

| Year | Correct Predictions | Total Samples | Accuracy |
|---|---:|---:|---:|
| 2023 | 374 | 412 | 90.78% |
| 2024 | 345 | 412 | 83.74% |
| 2025 | 382 | 412 | 92.72% |

**Important note on experimental interpretation:** The 2024 configuration was retrospectively selected using the results from that year. Therefore, the 2024 accuracy should not be interpreted as an independent test result obtained without any involvement in configuration selection.

The repository also includes:
- Twelve baseline models and two ensemble approaches (RME and CME).
- Transformer-based and TVT-based ablation experiments.
- Single-branch and fixed-weight fusion comparisons.
- Disagreement-related and zero-residual diagnostic experiments.
- Archived predictions and experimental records for reproducibility.

---

## 2. Repository Structure

The repository is organized as follows:

```text
.
├── run.py
├── run_chapter4.py
├── verify_delivery.py
│
├── config/
│   └── trial35.json
│
├── prepared/
│
├── model/
│
├── chapter4/
│   ├── baselines/
│   │   └── run.py
│   │
│   ├── ablation/
│   │   └── run.py
│   │
│   ├── input_preparation/
│   │   ├── rebuild_nti.py
│   │   ├── refit_temporal_2025.py
│   │   ├── prepare.py
│   │   └── README.md
│   │
│   └── report_benchmarks.py
│
├── bundle/
│   ├── model_code/
│   ├── data/
│   └── weights/
│
├── historical_upstream/
│
├── results/
│
├── reference/
│
├── environments/
│
├── verification/
│
├── tools/
│
├── SHA256SUMS.txt
└── DELIVERY_SHA256.json
```

### Main components

| Directory / File | Description |
|---|---|
| `run.py` | Main forecasting model execution entry point. |
| `run_chapter4.py` | Experimental replay, model execution, and reporting workflows. |
| `model/` | Main model implementation and fusion-related components. |
| `config/` | Experimental configurations, including the final `trial35.json`. |
| `prepared/` | Frozen inputs and prepared experimental data. |
| `bundle/model_code/` | Packaged model implementation and supporting source code. |
| `bundle/data/` | Packaged research data and model inputs. |
| `bundle/weights/` | Frozen model weights and related components. |
| `chapter4/baselines/` | Baseline training and evaluation pipelines. |
| `chapter4/ablation/` | Training and evaluation pipelines for ablation experiments. |
| `chapter4/input_preparation/` | Input reconstruction and auxiliary temporal-prior preparation. |
| `historical_upstream/` | Historical upstream implementations, source code, weights, and associated licenses. |
| `results/` | Archived predictions, experimental records, and configuration trajectories. |
| `reference/` | Supporting experimental references and documentation. |
| `environments/` | Environment specifications and verification utilities. |
| `verification/` | Verification results from the delivered package. |

---

## 3. Experimental Design

The experimental implementation covers the following research components.

### 3.1 Annual Forecasting and Uncertainty Evaluation

The main forecasting pipeline is implemented through:

- `run.py`
- `run_chapter4.py`

The final model uses the configuration in `config/trial35.json`.

The evaluation workflow includes annual forecasting, paired performance evaluation, uncertainty analysis, and visualization.

### 3.2 Baseline Comparisons

The baseline experimental pipeline is implemented in:

`chapter4/baselines/run.py`

It supports twelve baseline models and two ensemble approaches:

- RME
- CME

The baseline experiments include classical machine-learning models, neural-network-based models, and GPU-dependent models.

Each formal baseline model group uses ten random seeds.

The evaluation stage constructs the RME and CME ensemble results from the validation and test probabilities of the corresponding base models.

### 3.3 Ablation Studies

The ablation pipeline is implemented in:

`chapter4/ablation/run.py`

The experimental configurations include:

- TT
- A0
- R3
- A2

A2 is a matched ablation configuration in which the temporal-change branch is removed.

The three TVT experimental groups have complete archives of fifteen training runs each, corresponding to three forecasting years and five random seeds.

The default TVT training configuration uses ten training epochs.

### 3.4 Additional Diagnostic Experiments

Additional experiments are implemented through:

- `run_chapter4.py`
- `model/`
- `chapter4/report_benchmarks.py`

They cover:

- Single-branch comparisons.
- Fixed-weight fusion.
- Adaptive gating diagnostics.
- Disagreement-related diagnostics.
- Zero-residual diagnostics.

The 2024 diagnostic experiments include:

- `no-disagreement`
- `zero-residual`

These experiments help examine the behavior of the proposed forecasting and fusion framework under different diagnostic settings.

---

## 4. Installation and Environment Setup

The experiments are organized into task-specific Conda environments to avoid dependency conflicts between different model implementations.

Before running any experiment, please read:

`environments/README_环境安装.txt`

The environment specifications should be followed according to the corresponding experimental task.

The required environments include:

- `tunnel-report`
- `tunnel-main`
- `tunnel-gpu`
- `tunnel-classical`
- `tunnel-neural-cpu`
- `tunnel-classical-linux`
- Additional teacher and upstream environments where required.

**Important:** The Python interpreter specified in the original README files and individual experiment directories refers to the interpreter of the corresponding Conda environment.

Make sure Conda is available from the command line before executing the commands below.

---

## 5. Reproducing the Experiments

All commands below should be executed from the repository root directory.

### 5.1 Step 1: Verify the Delivery Package

First, verify the integrity and completeness of the delivered files:

```bash
python -B verify_delivery.py
```

This verification checks the delivered package without installing additional dependencies or modifying existing Conda environments.

### 5.2 Step 2: Replay the Archived Experimental Results

To reproduce the reported experimental results using the archived predictions:

```bash
conda run -n tunnel-report python -B run_chapter4.py replay --output runs/replay_all
```

This workflow reproduces:

- Tables 4–11.
- Figures 6–8.
- A2 ablation results.
- Single-branch comparisons.
- Fixed-weight fusion comparisons.
- Adaptive gating diagnostics.

This is the recommended starting point for researchers who want to verify the reported results without retraining the models.

**Note:** Replay uses the frozen prediction archives. It does not perform model retraining.

### 5.3 Step 3: Re-run the Final TVT–RCEAL Model

To execute the final forecasting model using the provided frozen components:

```bash
conda run -n tunnel-main python -B run_chapter4.py run-model --output runs/model_all
```

Then verify the forecasting outputs:

```bash
conda run -n tunnel-main python -B tools/verify_results.py runs/model_all/forecast
```

The execution generates:

```text
runs/model_all/
├── forecast/
├── no-disagreement/
└── zero-residual/
```

This workflow retrains the residual head, calibration components, and gating mechanism using the packaged frozen components.

**Important:** This workflow does not pretrain the backbone models from scratch.

### 5.4 Step 4: Retrain the Ablation Models

The ablation experiments can be retrained using the following commands.

**Train TT:**

```bash
conda run -n tunnel-main python -B chapter4/ablation/run.py train --kind tt --output runs/tt_training
```

**Train the TVT ablation groups using GPU:**

```bash
conda run -n tunnel-gpu python -B chapter4/ablation/run.py train --kind tvt --device cuda --output runs/tvt_training
```

TVT training also supports CPU execution:

```bash
conda run -n neural-cpu python -B chapter4/ablation/run.py train --kind tvt --device cpu --output runs/tvt_training
```

The CPU alternative requires the corresponding neural CPU environment.

After training, reproduce the ablation evaluation:

```bash
conda run -n tunnel-report python -B chapter4/ablation/run.py replay --tt-results runs/tt_training/tt --tvt-results runs/tvt_training/tvt --fusion-results runs/model_all/forecast --output runs/ablation_new
```

The default TVT configuration covers:

- Three forecasting years.
- Five random seeds per year.
- Ten training epochs.
- Three TVT experimental groups: A0, R3, and A2.

The formal GPU training logs were generated using an NVIDIA A100 GPU.

### 5.5 Step 5: Retrain the Baseline Models

The baseline pipeline consists of preparation, verification, training, and evaluation stages.

**Stage 1: Prepare the baseline experiments**

```bash
conda run -n tunnel-classical python -B chapter4/baselines/run.py stage --output work/baselines
```

**Stage 2: Verify the prepared experiments**

```bash
conda run -n tunnel-classical python -B chapter4/baselines/run.py check --work work/baselines
```

**Stage 3: Train classical models**

```bash
conda run -n tunnel-classical python -B chapter4/baselines/run.py train --work work/baselines --group classical-local
```

**Stage 4: Train CPU-based neural models**

```bash
conda run -n tunnel-neural-cpu python -B chapter4/baselines/run.py train --work work/baselines --group cpu-neural
```

**Stage 5: Train Linux-dependent classical models**

For Linux environments, copy the repository and `work/baselines` to the Linux server.

Prepare the required dependencies:

- `vendor_classical_linux`
- `vendor_xgb_cpu_linux`

Then execute:

```bash
conda run -n tunnel-classical-linux python -B chapter4/baselines/run.py train --work work/baselines --group classical-linux
```

**Stage 6: Train GPU-based models**

Train FTT:

```bash
conda run -n tunnel-gpu python -B chapter4/baselines/run.py train --work work/baselines --group ftt
```

Train TabPFN:

```bash
conda run -n tunnel-gpu python -B chapter4/baselines/run.py train --work work/baselines --group tabpfn
```

**Stage 7: Evaluate all baseline models**

After completing the training stages, combine the outputs from different machines into the corresponding group directories under `work/baselines`.

Then execute:

```bash
conda run -n tunnel-report python -B chapter4/baselines/run.py evaluate --work work/baselines --output runs/baselines_new
```

The formal baseline experiments use ten random seeds for each group. A single-seed trial should not be considered a reproduction of the reported baseline experiments.

### 5.6 Step 6: Generate the Experimental Tables and Figures

After completing the model, baseline, and ablation experiments, generate the corresponding results for Chapter 4:

```bash
conda run -n tunnel-report python -B run_chapter4.py report --predictions runs/model_all/forecast --diagnostics runs/model_all --baselines runs/baselines_new/summary_metrics.csv --ablation runs/ablation_new/ablation.json --output runs/report_new
```

**Important distinction:**

- `replay` reproduces the archived experimental results.
- `report` generates the experimental tables and figures using newly generated results.

These two workflows serve different purposes and should not be confused.

---

## 6. Optional: Reconstructing Research Inputs

The repository also provides scripts for reconstructing selected research inputs and auxiliary temporal priors.

These procedures are optional and are not required for the standard replay workflow.

### 6.1 Reconstruct NTI Components and Inspection Histories

```bash
conda run -n tunnel-main python -B chapter4/input_preparation/rebuild_nti.py --output runs/nti_rebuilt
```

### 6.2 Refit the 2025 Auxiliary Temporal Prior

```bash
conda run -n tunnel-main python -B chapter4/input_preparation/refit_temporal_2025.py --output runs/prior2025_rebuilt
```

### 6.3 Prepare Reconstructed Inputs

```bash
conda run -n tunnel-main python -B chapter4/input_preparation/prepare.py --nti-archives runs/nti_rebuilt --temporal-2025 runs/prior2025_rebuilt --output runs/inputs_rebuilt
```

### 6.4 Re-run the Main Model Using Reconstructed Inputs

```bash
conda run -n tunnel-main python -B run.py --prepared-dir runs/inputs_rebuilt --years 2023 2024 2025 --output runs/model_rebuilt_inputs
```

The corresponding data-preparation procedures and sample-count information are documented in:

- `chapter4/input_preparation/`
- `bundle/data/tvt/`
- `prepared/manifest.json`

For further details, please refer to:

`chapter4/input_preparation/README.md`

---

## 7. Reproducibility Scope and Limitations

To ensure transparency and facilitate independent verification, the following distinctions should be noted.

### 7.1 What Is Included

The delivered package contains:

- Final model source code and training/fusion implementations.
- Experimental configurations.
- Frozen prepared inputs and labels.
- Frozen model weights and auxiliary priors.
- Archived prediction probabilities.
- Baseline and ablation training pipelines.
- Experimental evaluation and reporting scripts.
- Historical upstream source packages and associated licenses.
- File-integrity verification tools.

### 7.2 What Is Not Reproduced from Scratch

The package is a complete experimental reproduction package, but it is not a from-scratch pretraining package for every upstream model.

In particular:

1. The original modeling tensors are provided as fixed research inputs.
2. Historical TabICLv2 prediction probabilities are provided as frozen inputs.
3. Auxiliary temporal probabilities for 2022–2024 are provided as fixed research inputs.
4. The historical hyperparameter-search process is not repeated in its entirety.
5. The backbone models are not pretrained from scratch during the standard `run-model` workflow.

The optional input reconstruction procedures provide additional reproducibility for selected data-preparation and auxiliary-prior components.

For detailed methodological boundaries, consult:

`chapter4/input_preparation/README.md`

### 7.3 Computational Requirements

Different experimental components require different computational resources.

| Experimental Component | Environment | Hardware |
|---|---|---|
| Archived result replay | `tunnel-report` | CPU |
| Final model execution | `tunnel-main` | CPU |
| TT ablation training | `tunnel-main` | CPU |
| TVT ablation training | `tunnel-gpu` | GPU |
| Classical baseline training | `tunnel-classical` | CPU |
| Neural baseline training | `tunnel-neural-cpu` | CPU |
| FTT and TabPFN training | `tunnel-gpu` | GPU |
| Result evaluation and reporting | `tunnel-report` | CPU |

GPU-dependent environment installation may require internet access.

The GPU environment was not fully retrained during the packaging and delivery process. The archived results and verification records are provided to support independent inspection.

---

## 8. Output Directory Requirements

All experiment output directories must not already exist before execution.

For example:

```bash
--output runs/replay_all
```

The directory `runs/replay_all` must not exist before running the command.

This requirement applies to the replay, model execution, baseline, ablation, and reporting workflows.

Please use different output directory names for separate experimental runs to avoid overwriting or mixing results.

---

## 9. File Integrity and Verification

Two checksum-related files are included in the repository:

- `SHA256SUMS.txt`: Checksum manifest from the source package.
- `DELIVERY_SHA256.json`: Checksum manifest generated for the complete delivered package.

To verify the package:

```bash
python -B verify_delivery.py
```

The verification process does not install dependencies and does not modify the existing Conda environments.

Additional verification records are available in:

`verification/`

---

## 10. Citation

If you use this repository or its experimental implementation in your research, please cite the associated paper:

```text
[Authors]. (Year).
Risk-Aware Forecasting of Tunnel Deterioration Condition
Using Temporal Transformers and Evidence-Adaptive Learning.
[Journal / Conference].
[DOI]
```

The bibliographic information will be updated following publication.

---

## 11. Acknowledgements

This repository accompanies research on data-driven tunnel deterioration forecasting and risk-aware infrastructure management.

We hope that the provided source code, experimental configurations, archived predictions, and reproduction workflows will facilitate independent verification and further research in intelligent infrastructure condition assessment and maintenance planning.

For questions regarding the implementation or experimental reproduction, please contact the corresponding author.

---

**Repository Version:** Final experimental delivery package  
**Main Model:** TVT–RCEAL  
**Main Configuration:** `config/trial35.json`  
**Forecasting Years:** 2023, 2024, and 2025
