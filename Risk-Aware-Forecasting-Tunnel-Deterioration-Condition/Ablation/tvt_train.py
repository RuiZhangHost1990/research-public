"""Original matched training procedure for the A0, R3 and A2 TVT arms."""
from dataclasses import replace
import json
import os
import sys
from pathlib import Path
import time

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np

BUNDLE = Path(__file__).resolve().parents[2] / "bundle"
FOLDS = BUNDLE / "data" / "tvt"
sys.path.insert(0, str(BUNDLE / "model_code"))


def fit(job):
    import torch
    from ablation_model import build_model, arm_losses, TVTConfig, sample_weights, task_weights, PACK_KEYS, load_layout

    year, arm, seed, output, device, epochs = job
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
        risk = fold["train_risk"]
        fallback = fold["test_fallback"].astype(bool)
        last = fold["test_last"]
    config = replace(TVTConfig(), use_rhal=arm in ("R2", "R3"))
    model = build_model(arm, load_layout(FOLDS / f"{year}.json"), config).to(device)
    train = {key: value.to(device) for key, value in train.items()}
    test = {key: value.to(device) for key, value in test.items()}
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    sample = sample_weights(y.numpy(), risk, config) if arm in ("R1", "R3") else np.ones(len(y))
    y, previous = y.to(device), previous.to(device)
    active = torch.tensor([1., float(arm != "B3"), float(arm not in ("B2", "B3"))], device=device)
    beta = 0. if arm == "B1" else config.ordinal_beta
    ema = []
    log = []
    sampler = torch.Generator().manual_seed(seed + 8191)

    for epoch in range(epochs):
        model.train()
        sample_weight = torch.as_tensor(sample if epoch >= config.warmup_epochs else np.ones(len(y)), dtype=torch.float32, device=device)
        task_weight = torch.as_tensor(task_weights(ema, config, epoch), dtype=torch.float32, device=device)
        totals = np.zeros(3)
        objective = 0.
        for idx in torch.randperm(len(y), generator=sampler).split(config.batch_size):
            grade, direction = model(*(train[key][idx] for key in PACK_KEYS))
            losses = arm_losses(arm, grade, direction, y[idx], previous[idx], beta)
            loss = (losses * active * task_weight * sample_weight[idx, None]).sum(1).mean()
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
        ema.append(means if not ema else config.ema_decay * ema[-1] + (1-config.ema_decay) * means)
        log.append({"epoch": epoch+1, "objective": objective/len(y), "components": means.tolist(),
                    "sample_weight_range": [float(sample_weight.min()), float(sample_weight.max())],
                    "task_weights": task_weight.tolist()})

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
    stem = f"{year}_{arm}_{seed}"
    np.save(output / f"{stem}.npy", probs, allow_pickle=False)
    if direction_batches:
        q = np.zeros((len(last), 3), dtype=np.float64)
        q[~fallback] = np.concatenate(direction_batches)
        q[fallback, 1] = 1.
        np.save(output / f"{stem}_direction.npy", q, allow_pickle=False)
    record = {"year": year, "arm": arm, "seed": seed, "n_train": len(y), "parameters": params,
              "seconds": round(time.monotonic()-started, 2), "torch": torch.__version__, "device": torch.cuda.get_device_name() if device == "cuda" else device, "epochs": log}
    (output / f"{stem}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return year, arm, seed, params, record["seconds"]


