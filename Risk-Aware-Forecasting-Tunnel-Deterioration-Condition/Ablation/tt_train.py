"""Fit the longest-window TT-ordinal control reported in Chapter 4."""
from pathlib import Path
import sys

import numpy as np


SOURCE = Path(__file__).resolve().parent / "tt_source"


def fit_years(years, seeds, epochs, threads, output):
    import torch

    sys.path.insert(0, str(SOURCE))
    import TemporalTransformer_processed4_2025_clean as clean

    core = clean.experiment.core
    data, _, _ = clean.load_without_ambiguous_tunnels()
    config = next(candidate for candidate in core.CANDIDATES if candidate.name == "TT-ordinal")
    device = torch.device("cpu")
    torch.set_num_threads(threads)
    original_weights = core.class_weights
    for year in years:
        end = year - 1
        anchor_start = year - 4
        history = data[data["Data Year"].between(2018, end)]
        expected_years = set(range(2018, year))
        ids = [
            key for key, group in history.groupby("Tunnel Key")
            if expected_years.issubset(group["Data Year"])
        ]
        cohort = data[data["Tunnel Key"].isin(ids) & (data["Data Year"] <= year)].copy()
        expected_ids = sorted(set(ids) & set(cohort.loc[cohort["Data Year"] == year, "Tunnel Key"]))
        pre = core.make_preprocessor(cohort[cohort["Data Year"].between(anchor_start, end)])
        _, _, anchor_labels, _, _ = core.build_training_samples(cohort, anchor_start, end, 7, pre)
        x, mask, y, _, _ = core.build_training_samples(cohort, 2018, end, 7, pre)
        x_test, mask_test, records, last = core.build_forecast_samples(
            cohort, tuple(range(2018, year)), year, 7, pre,
        )
        if records["Tunnel Key"].tolist() != expected_ids or len(records) != 412:
            raise ValueError(f"Unexpected TT test cohort for {year}")

        fixed_weights = original_weights(anchor_labels, device)
        core.class_weights = lambda labels, target: fixed_weights.to(target)
        actual = records["Actual Condition"].to_numpy()
        window = f"2018-{end}"
        seed_rows, predictions = [], []
        try:
            for seed in seeds:
                model = core.fit_full(x, mask, y, 7, config, epochs, device, seed)
                probabilities = core.predict_probs(model, x_test, mask_test, device, 64)
                predictions.append(probabilities)
                row = {"Window": window, "Seed": seed, **core.metrics(actual, probabilities.argmax(1) + 1)}
                seed_rows.append(row)
                print(f"TT-ordinal {year} seed {seed}: accuracy {row['Accuracy']:.5f}", flush=True)
        finally:
            core.class_weights = original_weights

        mean = np.mean(predictions, axis=0)
        predicted = mean.argmax(1) + 1
        summary = {
            "Window": window, "History Years": len(expected_years), "Training Tunnels": len(ids),
            "Training Samples": len(y), "Test Samples": len(records), "Features": x.shape[-1],
            "Epochs": epochs, "Seeds": len(seeds), **core.metrics(actual, predicted),
        }
        details = [
            {
                "Window": window, "Tunnel Key": key, "Actual": int(actual[i]),
                "Transformer": int(predicted[i]), "Persistence": int(last[i]),
                **{f"P{j+1}": float(mean[i, j]) for j in range(4)},
            }
            for i, key in enumerate(expected_ids)
        ]
        np.savez_compressed(
            output / f"{year}_seed_probabilities.npz",
            ids=np.array(expected_ids, dtype=str), seeds=np.array(seeds), probabilities=np.stack(predictions),
        )
        yield year, {
            "target": year, "summary": [summary], "details": details, "seeds": seed_rows,
            "protocol": {
                "source": "Packaged four FinalWorking workbooks with conflicting tunnel identifiers excluded",
                "preprocessing_and_class_weight_anchor": f"{anchor_start}-{end}",
                "max_sequence_length": 7, "device": "cpu", "threads": threads,
            },
        }
