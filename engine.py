"""Train and load the A0 baseline on the archived annual splits."""
import json
import os
from pathlib import Path
import time

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np

from checkpoints import load_checkpoint, save_checkpoint

FOLDS = Path(__file__).resolve().parent / "data"


def fit(job):
    import torch
    from model import TVT, component_losses, TVTConfig, PACK_KEYS, load_layout

    year, seed, output, device, epochs = job
    arm = "A0"
    output = Path(output)
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    started = time.monotonic()
    torch.manual_seed(seed)
    with np.load(FOLDS / f"{year}.npz", allow_pickle=False) as fold:
        train = {key: torch.from_numpy(fold[f"train_{key}"]) for key in PACK_KEYS}
        test = {key: torch.from_numpy(fold[f"test_{key}"]) for key in PACK_KEYS}
        y = torch.from_numpy(fold["train_y0"]).long()
        previous = torch.from_numpy(fold["train_previous_grade"]).long()
        fallback = fold["test_fallback"].astype(bool)
        last = fold["test_last"]
    config = TVTConfig(use_rhal=False)
    model = TVT(load_layout(FOLDS / f"{year}.json"), config).to(device)
    train = {key: value.to(device) for key, value in train.items()}
    test = {key: value.to(device) for key, value in test.items()}
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    y, previous = y.to(device), previous.to(device)
    # Original A0 loss uses unit sample and task weights throughout training.
    sample_weight = torch.ones(len(y), dtype=torch.float32, device=device)
    task_weight = torch.ones(3, dtype=torch.float32, device=device)
    log = []
    sampler = torch.Generator().manual_seed(seed + 8191)

    for epoch in range(epochs):
        model.train()
        totals = np.zeros(3)
        objective = 0.
        for idx in torch.randperm(len(y), generator=sampler).split(config.batch_size):
            grade, direction = model(*(train[key][idx] for key in PACK_KEYS))
            losses = component_losses(grade, direction, y[idx], previous[idx], config.ordinal_beta)
            loss = (losses * task_weight * sample_weight[idx, None]).sum(1).mean()
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite loss: {year} {arm} {seed}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
            if not torch.isfinite(norm):
                raise ValueError(f"Non-finite gradient: {year} {arm} {seed}")
            optimizer.step()
            totals += losses.detach().double().sum(0).cpu().numpy()
            objective += float(loss.detach()) * len(idx)
        means = totals / len(y)
        log.append({"epoch": epoch+1, "objective": objective/len(y), "components": means.tolist(),
                    "sample_weight_range": [float(sample_weight.min()), float(sample_weight.max())],
                    "task_weights": task_weight.tolist()})

    stem = f"{year}_{arm}_{seed}"
    save_checkpoint(output / f"{stem}.pt", model, config, year, arm, seed, epochs)
    predict(model, test, fallback, last, config, output, stem)
    record = {"year": year, "arm": arm, "seed": seed, "n_train": len(y), "parameters": params,
              "seconds": round(time.monotonic()-started, 2), "torch": torch.__version__, "device": torch.cuda.get_device_name() if device == "cuda" else device, "epochs": log}
    (output / f"{stem}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return year, arm, seed, params, record["seconds"]


def predict(model, test, fallback, last, config, output, stem):
    import torch
    from model import PACK_KEYS

    model.eval()
    batches = []
    direction_batches = []
    with torch.inference_mode():
        for idx in torch.from_numpy(np.flatnonzero(~fallback)).split(config.batch_size):
            grade, direction = model(*(test[key][idx] for key in PACK_KEYS))
            batches.append(grade.softmax(1).cpu().numpy())
            if direction is not None:
                direction_batches.append(direction.softmax(1).cpu().numpy())
    probs = np.empty((len(last), 4), dtype=np.float64)
    probs[~fallback] = np.concatenate(batches)
    probs[fallback] = np.eye(4)[last[fallback] - 1]
    if not np.isfinite(probs).all() or not np.allclose(probs.sum(1), 1., atol=1e-6):
        raise ValueError("Invalid grade probability")
    np.save(output / f"{stem}.npy", probs, allow_pickle=False)
    if direction_batches:
        q = np.zeros((len(last), 3), dtype=np.float64)
        q[~fallback] = np.concatenate(direction_batches)
        q[fallback, 1] = 1.
        np.save(output / f"{stem}_direction.npy", q, allow_pickle=False)


def infer_year(year, seeds, epochs, weights, output, device):
    import torch
    from model import TVT, TVTConfig, PACK_KEYS, load_layout

    torch.set_num_threads(1)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    with np.load(FOLDS / f"{year}.npz", allow_pickle=False) as fold:
        test = {key: torch.from_numpy(fold[f"test_{key}"]).to(device) for key in PACK_KEYS}
        fallback = fold["test_fallback"].astype(bool)
        last = fold["test_last"]
    layout = load_layout(FOLDS / f"{year}.json")
    arm = "A0"
    config = TVTConfig(use_rhal=False)
    model = TVT(layout, config).to(device)
    for seed in seeds:
        stem = f"{year}_{arm}_{seed}"
        load_checkpoint(weights / f"{stem}.pt", model, config, year, arm, seed, epochs)
        predict(model, test, fallback, last, config, output, stem)
        record = json.loads((weights / f"{stem}.json").read_text(encoding="utf-8"))
        record["inference"] = {"device": device, "torch": str(torch.__version__)}
        (output / f"{stem}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"TVT inference completed: {year} {arm} ({len(seeds)} seeds)", flush=True)
