# Risk-Aware Forecasting of Tunnel Deterioration Condition

This release provides the **Temporal–Variate Dual-Branch Transformer (TVT)** baseline and the **TabICLv2** pretrained classifier used in the study. The TVT scripts reproduce the rows labeled *TVT* in Table 8 and *Base TVT* in Table 9. The TabICLv2 checkpoint is provided separately. The commands below evaluate the TVT baseline alone.

## Contents

| Directory | Contents |
| --- | --- |
| [TVT](TVT/) | Model definition, training and inference code, prepared annual inputs, scoring labels and integrity checks |
| [TVT-checkpoint](TVT-checkpoint/) | Five TVT checkpoints for each of 2023, 2024 and 2025, paired training records and a [SHA-256 index](TVT-checkpoint/index.csv) |
| [TabICLv2](TabICLv2/) | Original `tabicl-classifier-v2-20260212.ckpt`, [source, license and loading example](TabICLv2/README.md) |

The two types of checkpoint use different model architectures. The TVT runner uses only the files in `TVT/` and `TVT-checkpoint/`.

## Quick start

Run all commands from the directory containing this README. If you cloned the project, install [Git LFS](https://git-lfs.com/) and run `git lfs pull` in the repository to retrieve the TabICLv2 file. The full distribution ZIP already contains the model file.

The following command checks the released code, inputs, training records and all 16 checkpoints against [the manifest](TVT/sha256.json). It uses the Python standard library and does not load serialized models.

```sh
python -B TVT/run.py check
```

For TVT, create an isolated CPU environment or use an existing one with the following versions.

```sh
conda create -n tunnel-tvt python=3.8.19 pip=24.0 -y
conda activate tunnel-tvt
python -m pip install numpy==1.24.3
python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cpu
python -B TVT/run.py infer --output runs/paper
```

The runner writes `runs/paper/metrics.csv` and one `predictions.csv` per year. Each prediction includes the tunnel identifier, last valid grade, fallback flag, predicted grade, four grade probabilities and three transition-direction probabilities. The direction columns are ordered as improvement, stability and deterioration. Use a new output directory for every run.

To forecast 2024 without reading the target-year labels, run

```sh
python -B TVT/run.py infer --years 2024 --predict-only --output runs/forecast_2024
```

## TVT baseline results

The model predicts the next year's recorded condition grade on a scale from 1 to 4. Each annual split contains 412 tunnels. TVT predicts 407 cases and the remaining five retain their most recent valid grade under the study's fallback rule. The scorer evaluates all 412 cases. For each tunnel, the runner averages the four-grade probability vectors across five seeds before selecting the most probable grade.

| Forecast year | Training examples | Correct / total | Overall accuracy | Macro-F1 | Changes correctly graded | Stable cases falsely flagged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2023 | 1,626 | 342 / 412 | 83.01% | 76.47% | 8 | 43 |
| 2024 | 2,033 | 325 / 412 | 78.88% | 72.73% | 9 | 18 |
| 2025 | 2,440 | 358 / 412 | 86.89% | 85.41% | 3 | 32 |

A change is counted as correctly graded only when the predicted grade matches the observed new grade. A false alarm occurs when the observed grade stays the same but the prediction changes.

## Model and training

[TVT](TVT/model.py) encodes relationships between variables, changes between historical observations and attributes that remain constant within a tunnel's observation window. The model combines these representations to predict condition grade and transition direction. The A0 baseline uses unit sample and task weights. The [training loop](TVT/engine.py) uses the same five seeds for each year.

| Setting | Value |
| --- | --- |
| Hidden dimension, attention heads, encoder layers, feed-forward dimension | 32, 4, 1, 96 |
| Dropout, ordinal loss coefficient | 0.10, 0.25 |
| Optimizer, learning rate, weight decay | AdamW, 0.0008, 0.0001 |
| Batch size, epochs, gradient clipping norm | 64, 10, 1.0 |
| Seeds | 20260923, 20260924, 20260925, 20260926, 20260927 |

The TVT weights were regenerated using the original inputs, settings and seeds and checked against the archived predictions. The [index](TVT-checkpoint/index.csv) marks these files as `refit_verified`. Each `.ckpt` is a native PyTorch checkpoint containing a `state_dict`, training configuration, year, seed and epoch count. Keep the matching `.json` record beside each checkpoint. This release retains the model tensors and only the configuration fields used by the baseline.

To train on the supplied annual splits and reload the resulting weights, run

```sh
python -B TVT/run.py train --device cpu --output runs/trained
python -B TVT/run.py infer --device cpu --weights runs/trained --output runs/reloaded
```

For a single year, add the same `--years` value to both commands. Annual features differ across splits. Load the checkpoint for the corresponding year.

The reference retraining environment used Linux x86-64, an NVIDIA A100-SXM4-80GB, Python 3.10.20, NumPy 1.24.3, PyTorch 2.2.0 and CUDA 12.1. To use a compatible GPU, create the environment below and pass `--device cuda`. Training results can vary across hardware and software builds.

```sh
conda create -n tunnel-tvt-gpu -c pytorch -c nvidia -c defaults python=3.10.20 numpy=1.24.3 pytorch=2.2.0 pytorch-cuda=12.1 -y
conda activate tunnel-tvt-gpu
```

## Data and scope

The [annual splits](TVT/data/) are prepared from the U.S. National Tunnel Inventory. Each forecasting year has a separate input archive, feature layout and scoring archive. Training outcomes end in the preceding year. This release starts from these prepared inputs. Its reproducibility scope is the standalone TVT baseline. The separately distributed TabICLv2 file is the pretrained model named in the manuscript.


---

**Repository Version:** Final experimental delivery package  
**Main Model:** TVT–RCEAL  
**Main Configuration:** `config/trial35.json`  
**Forecasting Years:** 2023, 2024, and 2025
