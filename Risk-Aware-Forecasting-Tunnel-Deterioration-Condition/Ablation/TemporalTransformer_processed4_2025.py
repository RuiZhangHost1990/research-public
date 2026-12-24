from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix

import TemporalTransformer_raw4_improved as core


ROOT = Path(__file__).resolve().parent / "inputs"
OUTPUT = (Path.cwd() / "tt_original_outputs" / "processed_4workbook_v3" / "model_data")
FILES = [
    "FinalWorking-Data-classes-csv-1.xlsx",
    "FinalWorking-Data-classes-csv-2023.xlsx",
    "FinalWorking-Data-classes-csv-2024.xlsx",
    "FinalWorking-Data-classes-csv-2025.xlsx",
]
WINDOWS = {
    2022: tuple(range(2018, 2022)),
    2023: tuple(range(2019, 2023)),
    2024: tuple(range(2020, 2024)),
    2025: tuple(range(2018, 2025)),
}
core.NUMERIC_FEATURES = core.BASE_NUMERIC
SEED = 20260923


def load_processed() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frames = []
    profile = []
    for name in FILES:
        frame = pd.read_excel(ROOT / name, na_values=[" ", ""])
        frame["Source File"] = name
        frames.append(frame)
        profile.append({
            "Source File": name,
            "Rows Read": len(frame),
            "Columns": len(frame.columns) - 1,
            "Years": ", ".join(map(str, sorted(frame["Data Year"].dropna().astype(int).unique()))),
        })
    data = pd.concat(frames, ignore_index=True)
    data["Data Year"] = pd.to_numeric(data["Data Year"], errors="coerce")
    data["Tunnel Condition"] = pd.to_numeric(data["Tunnel Condition"], errors="coerce")
    data["Tunnel Key"] = data["Tunnel Number"].map(core.tunnel_key)
    data["_complete"] = data.notna().sum(axis=1)
    duplicates = data[data.duplicated(["Data Year", "Tunnel Key"], keep=False)].copy()
    label_conflicts = int(duplicates.groupby(["Data Year", "Tunnel Key"])["Tunnel Condition"].nunique().gt(1).sum())
    excess = int(data.duplicated(["Data Year", "Tunnel Key"]).sum())
    data = (
        data.sort_values(["Data Year", "Tunnel Key", "_complete", "Source File"])
        .drop_duplicates(["Data Year", "Tunnel Key"], keep="last")
        .drop(columns="_complete")
    )
    data = data[data["Data Year"].between(2018, 2025) & data["Tunnel Condition"].isin([1, 2, 3, 4])].copy()
    data["Data Year"] = data["Data Year"].astype(int)
    data["Tunnel Condition"] = data["Tunnel Condition"].astype(int)
    for col in core.NUMERIC_FEATURES:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    for col in core.CATEGORICAL_FEATURES:
        data[col] = data[col].where(data[col].notna(), "<MISSING>").astype(str)
    data = data.sort_values(["Tunnel Key", "Data Year"]).reset_index(drop=True)
    quality = pd.DataFrame([
        {"Check": "Rows read", "Value": sum(len(f) for f in frames)},
        {"Check": "Duplicate excess removed", "Value": excess},
        {"Check": "Duplicate groups with conflicting labels", "Value": label_conflicts},
        {"Check": "Valid rows after deduplication", "Value": len(data)},
        {"Check": "Unique tunnels", "Value": data["Tunnel Key"].nunique()},
    ])
    return data, pd.DataFrame(profile), quality


def persist_prob(last: np.ndarray) -> np.ndarray:
    return core.persistence_probs(last)


def candidate_predictions(tt: np.ndarray, last: np.ndarray) -> list[tuple[str, np.ndarray, dict]]:
    out = []
    pers = persist_prob(last)
    for alpha in np.linspace(0, 1, 21):
        probs = core.blend_probs(tt, pers, float(alpha))
        out.append((f"Blend {alpha:.2f}", probs, {"rule": "blend", "alpha": float(alpha)}))
    # Change only where the Transformer gives clear independent evidence.
    tt_choice = tt.argmax(axis=1) + 1
    for threshold in [0.65, 0.75, 0.85, 0.95]:
        use_tt = (tt.max(axis=1) >= threshold) & (tt_choice != last)
        probs = np.where(use_tt[:, None], tt, pers)
        out.append((f"Gate {threshold:.2f}", probs, {"rule": "gate", "threshold": threshold}))
    return out


def apply_rule(tt: np.ndarray, last: np.ndarray, rule: dict) -> np.ndarray:
    pers = persist_prob(last)
    if rule["rule"] == "blend":
        return core.blend_probs(tt, pers, rule["alpha"])
    use_tt = (tt.max(axis=1) >= rule["threshold"]) & (tt.argmax(axis=1) + 1 != last)
    return np.where(use_tt[:, None], tt, pers)


def make_outputs(records: pd.DataFrame, tt: np.ndarray, final: np.ndarray, rule_name: str, stage: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    comparison = records.copy()
    comparison.insert(0, "Stage", stage)
    comparison["Transformer Prediction"] = tt.argmax(axis=1) + 1
    comparison["Predicted Condition"] = final.argmax(axis=1) + 1
    comparison["Confidence"] = final.max(axis=1)
    comparison["Selected Rule"] = rule_name
    for label in range(1, 5):
        comparison[f"Probability Condition {label}"] = final[:, label - 1]
    comparison["Correct"] = comparison["Predicted Condition"].eq(comparison["Actual Condition"])
    comparison["Ordinal Error"] = comparison["Predicted Condition"] - comparison["Actual Condition"]
    comparison["Absolute Error"] = comparison["Ordinal Error"].abs()
    prediction = comparison.drop(columns=["Actual Condition", "Correct", "Ordinal Error", "Absolute Error"])
    return prediction, comparison


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    core.set_seed(SEED)
    torch.set_num_threads(min(8, max(1, torch.get_num_threads())))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, profile, quality = load_processed()
    profile.to_csv(OUTPUT / "source_inventory.csv", index=False, encoding="utf-8-sig")
    quality.to_csv(OUTPUT / "data_quality.csv", index=False, encoding="utf-8-sig")
    print(f"device={device}; rows={len(data)}; quality={quality.to_dict(orient='records')}", flush=True)

    # Development: fit only outcome years through 2022; validate on 2023 and 2024.
    processor_dev = core.make_preprocessor(data[data["Data Year"].between(2018, 2022)])
    x_dev, m_dev, y_dev, g_dev, audit_dev = core.build_training_samples(data, 2018, 2022, 7, processor_dev)
    audit_dev.to_csv(OUTPUT / "development_training_audit.csv", index=False, encoding="utf-8-sig")
    val_parts = [core.build_forecast_samples(data, WINDOWS[year], year, 7, processor_dev) for year in [2023, 2024]]
    x_val = np.concatenate([part[0] for part in val_parts])
    m_val = np.concatenate([part[1] for part in val_parts])
    val_records = pd.concat([part[2] for part in val_parts], ignore_index=True)
    last_val = np.concatenate([part[3] for part in val_parts])
    actual_val = val_records["Actual Condition"].to_numpy()
    print(f"development samples={len(y_dev)}; validation samples={len(actual_val)}", flush=True)

    model_choices = []
    validation_probs = {}
    for i, cfg in enumerate(core.CANDIDATES):
        epoch, internal, log = core.fit_with_early_stopping(x_dev, m_dev, y_dev, g_dev, 7, cfg, device, SEED + i)
        model = core.fit_full(x_dev, m_dev, y_dev, 7, cfg, epoch, device, SEED + 100 + i)
        probs = core.predict_probs(model, x_val, m_val, device, cfg.batch_size)
        score = core.metrics(actual_val, probs.argmax(axis=1) + 1)
        model_choices.append({"Configuration": cfg.name, "Selected Epochs": epoch, **internal, **{f"Validation {k}": v for k, v in score.items()}})
        validation_probs[cfg.name] = probs
        pd.DataFrame(log).to_csv(OUTPUT / f"training_log_{cfg.name}.csv", index=False, encoding="utf-8-sig")
        print(f"candidate={cfg.name}, epochs={epoch}, val accuracy={score['Accuracy']:.4f}, val macro-F1={score['Macro F1']:.4f}", flush=True)
    selection = pd.DataFrame(model_choices)
    selection["Selection Score"] = selection["Validation Macro F1"] - 0.03 * selection["Validation Mean Absolute Ordinal Error"]
    selection = selection.sort_values(["Selection Score", "Validation Accuracy"], ascending=False)
    selection.to_csv(OUTPUT / "model_selection.csv", index=False, encoding="utf-8-sig")
    best_name = str(selection.iloc[0]["Configuration"])
    best_cfg = next(cfg for cfg in core.CANDIDATES if cfg.name == best_name)
    tt_val = validation_probs[best_name]

    rule_rows = []
    rule_specs = {}
    for name, probs, spec in candidate_predictions(tt_val, last_val):
        met = core.metrics(actual_val, probs.argmax(axis=1) + 1)
        year_scores = {}
        for year in [2023, 2024]:
            mask = val_records["Forecast Year"].to_numpy() == year
            year_scores[f"{year} Accuracy"] = core.metrics(actual_val[mask], probs.argmax(axis=1)[mask] + 1)["Accuracy"]
        # Prefer the simpler persistence rule when validation scores are exactly equal.
        complexity = 0 if name == "Blend 0.00" else 1
        rule_rows.append({"Rule": name, **met, **year_scores, "Selection Score": met["Macro F1"] - 0.03 * met["Mean Absolute Ordinal Error"], "Complexity": complexity})
        rule_specs[name] = spec
    rules = pd.DataFrame(rule_rows).sort_values(["Selection Score", "Accuracy", "Complexity"], ascending=[False, False, True])
    rules.to_csv(OUTPUT / "rule_selection.csv", index=False, encoding="utf-8-sig")
    best_rule_name = str(rules.iloc[0]["Rule"])
    best_rule = rule_specs[best_rule_name]
    print(f"selected model={best_name}; rule={best_rule_name}; val accuracy={rules.iloc[0]['Accuracy']:.4f}", flush=True)
    val_final = apply_rule(tt_val, last_val, best_rule)
    _, val_comp = make_outputs(val_records, tt_val, val_final, best_rule_name, "2018-2022 train; 2023-2024 validation")
    val_comp.to_csv(OUTPUT / "development_validation_predictions.csv", index=False, encoding="utf-8-sig")

    all_predictions, all_comparisons, metrics_rows, confusion_rows, coverage_rows = [], [], [], [], []
    for offset, (year, years) in enumerate(WINDOWS.items()):
        start, end = years[0], years[-1]
        max_len = len(years)
        processor = core.make_preprocessor(data[data["Data Year"].between(start, end)])
        x_train, m_train, y_train, groups, audit = core.build_training_samples(data, start, end, max_len, processor)
        x_test, m_test, records, last = core.build_forecast_samples(data, years, year, max_len, processor)
        epoch, internal, _ = core.fit_with_early_stopping(x_train, m_train, y_train, groups, max_len, best_cfg, device, SEED + 500 + offset)
        tt, models = core.ensemble_probs(x_train, m_train, y_train, x_test, m_test, max_len, best_cfg, epoch, device, [SEED + 1000 + 2 * offset, SEED + 1001 + 2 * offset])
        final = apply_rule(tt, last, best_rule)
        stage = "Final 2025 held-out test" if year == 2025 else ("2023-2024 validation year; rolling refit" if year in [2023, 2024] else "Retrospective 2022 backtest")
        prediction, comparison = make_outputs(records, tt, final, best_rule_name, stage)
        prediction.to_csv(OUTPUT / f"predictions_{year}.csv", index=False, encoding="utf-8-sig")
        comparison.to_csv(OUTPUT / f"comparison_{year}.csv", index=False, encoding="utf-8-sig")
        all_predictions.append(prediction)
        all_comparisons.append(comparison)
        audit.to_csv(OUTPUT / f"training_audit_{year}.csv", index=False, encoding="utf-8-sig")
        actual = comparison["Actual Condition"].to_numpy()
        for model_name, pred in [
            ("Selected TemporalTransformer strategy", final.argmax(axis=1) + 1),
            ("TemporalTransformer only", tt.argmax(axis=1) + 1),
            ("Last-observed-condition baseline", last),
        ]:
            metrics_rows.append({
                "Forecast Year": year,
                "History Window": f"{start}-{end}",
                "Stage": stage,
                "Model": model_name,
                "Training Samples": len(y_train),
                "Training Tunnels": len(np.unique(groups)),
                "Encoded Features": x_train.shape[-1],
                "Selected Epochs": epoch,
                "Rule": best_rule_name if model_name.startswith("Selected") else "",
                **internal,
                **core.metrics(actual, pred),
            })
        matrix = confusion_matrix(actual, final.argmax(axis=1) + 1, labels=[1, 2, 3, 4])
        for i in range(4):
            for j in range(4):
                confusion_rows.append({"Forecast Year": year, "Actual Class": i + 1, "Predicted Class": j + 1, "Count": int(matrix[i, j])})
        coverage_rows.append({"Forecast Year": year, "Actual Rows": int(data["Data Year"].eq(year).sum()), "Eligible With Complete History": len(records), "Coverage": len(records) / int(data["Data Year"].eq(year).sum())})
        torch.save({"state_dicts": [model.state_dict() for model in models], "model_config": asdict(best_cfg), "max_len": max_len, "input_dim": x_train.shape[-1], "history_years": years, "target_year": year, "rule": best_rule}, OUTPUT / f"TemporalTransformer_processed_{year}.pt")
        joblib.dump(processor, OUTPUT / f"preprocessor_{year}.joblib")
        chosen = core.metrics(actual, final.argmax(axis=1) + 1)
        print(f"{start}-{end}->{year}: n={len(records)}, accuracy={chosen['Accuracy']:.4f}, macro-F1={chosen['Macro F1']:.4f}; Transformer-only={core.metrics(actual, tt.argmax(axis=1)+1)['Accuracy']:.4f}; persistence={core.metrics(actual,last)['Accuracy']:.4f}", flush=True)

    pd.concat(all_predictions, ignore_index=True).to_csv(OUTPUT / "predictions_all.csv", index=False, encoding="utf-8-sig")
    pd.concat(all_comparisons, ignore_index=True).to_csv(OUTPUT / "comparisons_all.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(metrics_rows).to_csv(OUTPUT / "metrics_all_models.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(confusion_rows).to_csv(OUTPUT / "confusion_matrices.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(coverage_rows).to_csv(OUTPUT / "coverage.csv", index=False, encoding="utf-8-sig")
    method = {
        "source_files": FILES,
        "rolling_windows": {str(k): list(v) for k, v in WINDOWS.items()},
        "development_training_years": "2018-2022",
        "validation_years": [2023, 2024],
        "held_out_test_year": 2025,
        "selected_architecture": asdict(best_cfg),
        "selected_rule": {"name": best_rule_name, **best_rule},
        "selection_policy": "Model architecture and decision rule selected on 2023-2024 after fitting 2018-2022. Rolling models are then retrained using data available before each forecast year. 2025 was not inspected for tuning.",
        "coverage_policy": "Complete requested history and an actual target-year record are required; uncovered target-year tunnels are excluded from accuracy denominator.",
        "target_leakage_control": "No target-year field is included in inputs. Historical Tunnel Condition is a lagged input; target-year label is used only for evaluation.",
        "duplicate_policy": "Keep the row with the most non-null fields for duplicate year+tunnel; break ties by source filename.",
        "note": "The 2022 backtest is retrospective because global architecture/rule selection uses 2023-2024 validation. The 2025 year is the untouched final test.",
    }
    (OUTPUT / "method.json").write_text(json.dumps(method, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved={OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
