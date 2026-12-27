# Environment Installation and Verified Reproduction Scope

All commands should be executed from the root directory of this repository.

A 64-bit Miniconda or Anaconda installation is required. An internet connection is necessary for installing dependencies.

The provided YAML files are environment creation specifications, not complete operating-system images or offline wheel packages. **Each experimental task must be executed in its own dedicated Conda environment.**

Do not activate, modify, or overwrite the original server environment `liujunhong_LIBERO-PRO`. All environment names listed below refer to newly created, task-specific environments.

If an environment with the same name already exists, inspect it before proceeding. Do not overwrite it directly. An alternative environment name can be specified when creating a new environment:

```bash
conda env create -n <custom_environment_name> -f <environment_file.yml>
```

## 1. Main Model and Input Reconstruction

**Verified configuration:** Windows, Python 3.8.19, PyTorch 2.4.0, single-threaded CPU execution.

Create the environment:

```bash
conda env create -f environments/main.yml
```

Verify the environment:

```bash
conda run -n tunnel-main python -B environments/check_environment.py main
```

Run the main forecasting model:

```bash
conda run -n tunnel-main python -B run.py --years 2023 2024 2025 --output runs/main_new
```

**Notes:**

- The installed PyTorch package may include CUDA support; however, the model configuration explicitly uses `device=cpu` and does not require a GPU.
- `main.yml` additionally includes `openpyxl` for reading TT/NTI workbooks.
- The seven core dependencies are consistent with the root-level `requirements.txt`.

## 2. Metric Recalculation and Visualization

**Required Python version:** Python 3.11.

Create the environment:

```bash
conda env create -f environments/report.yml
```

Verify the environment:

```bash
conda run -n tunnel-report python -B environments/check_environment.py report
```

Reproduce the archived experimental results:

```bash
conda run -n tunnel-report python -B run_chapter4.py replay --output runs/report_new
```

**Notes:**

- This workflow recalculates evaluation metrics and generates figures from archived predictions.
- Model training is not performed.
- Neither PyTorch nor a GPU is required.

## 3. Classical Machine Learning Models on Windows

This environment supports the following classical models:

- Logistic Regression (LogReg)
- K-Nearest Neighbors (KNN)
- Decision Tree (DT)
- Random Forest (RF)

Create the environment:

```bash
conda env create -f environments/classical-windows.yml
```

Prepare the baseline experiments:

```bash
conda run -n tunnel-classical python -B chapter4/baselines/run.py stage --output work/baselines
```

Train the classical models:

```bash
conda run -n tunnel-classical python -B chapter4/baselines/run.py train --work work/baselines --group classical-local
```

**Note:** Hyperopt is loaded from the vendored package included in this repository. Its version should not be independently replaced.

## 4. CPU-based Neural Networks and TT

**Required configuration:** Python 3.10, PyTorch 2.2.0, and NumPy 1.26.4.

Create the environment:

```bash
conda env create -f environments/neural-cpu.yml
```

Train the CPU-based neural-network baselines:

```bash
conda run -n tunnel-neural-cpu python -B chapter4/baselines/run.py train --work work/baselines --group cpu-neural
```

**Notes:**

- TVT ablation experiments can also be executed on a CPU.
- However, the formal A0/R3/A2 experimental logs were generated using an NVIDIA A100-SXM4-80GB GPU.
- If strict reproduction of the historical software environment for TT is required, execute the TT training workflow using the `tunnel-main` environment with `--kind tt`.

## 5. Linux/CUDA Environment: FTT, TabPFN, and TVT Ablation Retraining

Create the GPU environment:

```bash
conda env create -f environments/gpu-linux.yml
```

Verify the GPU environment:

```bash
conda run -n tunnel-gpu python -B environments/check_environment.py gpu
```

**Environment configuration:**

- PyTorch 2.2.0.
- CUDA runtime 12.1.
- A compatible NVIDIA GPU driver must also be installed on the host system.

**Important verification notes:**

The original experimental logs confirm the use of PyTorch 2.2.0 and an NVIDIA A100 GPU. However, the exact CUDA build and NVIDIA driver versions were not fully recorded or fixed.

CUDA 12.1 is therefore the CUDA runtime specified in the provided installation recipe; it should not be interpreted as a verified record of the original experimental machine's driver or CUDA configuration.

The original entry points did not pin all versions of `psutil`, `requests`, and `PyYAML`. The provided installation recipe specifies:

- `psutil==5.9.0`
- `requests==2.31.0`
- `PyYAML==6.0.1`

These versions are provided as part of the delivery installation specification. They should not be interpreted as evidence that the complete GPU retraining workflow has been validated with this exact dependency combination.

**GPU retraining was not included in the local verification performed during this delivery.** A successful CUDA environment check is required before starting GPU-based training.

## 6. Classical Machine Learning Models on Linux

This environment supports:

- Support Vector Machine (SVM)
- XGBoost (XGB)
- CatBoost (CATB)
- Gradient Boosting Decision Tree (GBDT)

Create the environment:

```bash
conda env create -f environments/classical-linux.yml
```

The working directory must first be initialized using the `stage` command, and the relative directory structure of the packaged payload must be preserved.

For example, use:

```text
/data/tunnel-baseline-work
```

Install the Linux-specific classical-model dependencies:

```bash
conda run -n tunnel-classical-linux python -m pip install --target /data/tunnel-baseline-work/vendor_classical_linux -r chapter4/baselines/requirements-linux-workers.txt
```

Install the CPU version of XGBoost separately:

```bash
conda run -n tunnel-classical-linux python -m pip install --no-deps --target /data/tunnel-baseline-work/vendor_xgb_cpu_linux xgboost-cpu==3.0.5
```

Run the Linux classical-model training workflow:

```bash
conda run -n tunnel-classical-linux python -B chapter4/baselines/run.py train --work /data/tunnel-baseline-work --group classical-linux
```

**Additional note:** The Linux TabPFN runner also uses the `vendor_classical_linux` directory. The required vendor dependencies must therefore be prepared before running the corresponding TabPFN workflow.

## 7. Historical TabICLv2 Teacher Cache Environment

The historical TabICLv2 teacher-cache environment must be kept separate from the final main-model environment.

Create the environment:

```bash
conda env create -f environments/teacher.yml
```

**Historically verified configuration:**

- Python 3.11.14.
- PyTorch 2.5.1 (CPU).

These versions are documented in:

`scheme2/`  
`historical_upstream/`  
`requirements-teacher.txt`

TabICL 2.2.0, einops 0.8.1, and the official model weights are provided in the historical upstream package and loaded by the corresponding execution entry point.

For execution instructions, refer to:

`historical_upstream/README_历史上游说明.txt`

**Important limitations:**

- The historical full Scope environment does not have a strictly locked dependency specification.
- The original dependency list and inventory have been retained for traceability.
- It should not be claimed that all historical scripts have been verified on a newly configured machine.

## 8. Environment Verification and Archiving

To preserve the installed package information for each experimental environment, the following commands can be used.

Export the installed Python packages:

```bash
conda run -n <environment_name> python -m pip freeze > <environment_name>_pip_freeze.txt
```

Export the explicit Conda package specifications:

```bash
conda list -n <environment_name> --explicit > <environment_name>_conda_explicit.txt
```

**Important considerations:**

- Do not use a `conda_explicit` export to recreate an environment across different operating systems.
- YAML files are provided for environment creation.
- `pip freeze` files are intended for dependency inspection and verification.
- Random seeds, experimental inputs, and probability aggregation procedures must remain unchanged when switching environments.

Differences in CPU/GPU hardware and numerical libraries may affect floating-point operations and retraining results.

By contrast, recalculating metrics from frozen prediction probabilities provides a direct verification of the numerical results reported in the paper, without introducing additional model-training variability.

## 9. Additional Verification Information

During the current delivery verification, the main environment was tested with a PyTorch build reporting CUDA 11.8, although model execution was performed on the CPU.

The corresponding verification record is available at:

`verification/main_environment.json`

The provided `main.yml` retains the original core PyTorch version:

`torch==2.4.0`

If the corresponding CUDA-enabled PyTorch build is required, create a separate environment and use the official PyTorch cu118 installation source to install PyTorch 2.4.0.

The `pip_freeze` records under `verification/` capture the complete existing machine environment and may therefore contain unrelated packages.

**For environment installation, prioritize the task-specific YAML specifications provided in the `environments/` directory rather than using the full-machine `pip_freeze` records.**

---

## Summary of Environment Requirements

| Environment | Main Purpose | Python / Framework | Hardware |
|---|---|---|---|
| `tunnel-main` | Main model and input reconstruction | Python 3.8.19 / PyTorch 2.4.0 | CPU |
| `tunnel-report` | Metric recalculation and visualization | Python 3.11 | CPU |
| `tunnel-classical` | Windows classical ML models | Specified in YAML | CPU |
| `tunnel-neural-cpu` | CPU neural networks | Python 3.10 / PyTorch 2.2.0 | CPU |
| `tunnel-gpu` | FTT, TabPFN, and TVT ablations | PyTorch 2.2.0 / CUDA runtime 12.1 | NVIDIA GPU |
| `tunnel-classical-linux` | Linux classical ML models | Specified in YAML | CPU |
| Historical teacher environment | TabICLv2 teacher-cache workflow | Python 3.11.14 / PyTorch 2.5.1 | CPU |

**Reproducibility principle:** Use the task-specific environment specifications, preserve the original experimental inputs and random seeds, and distinguish between verification using frozen predictions and results obtained through independent model retraining.
