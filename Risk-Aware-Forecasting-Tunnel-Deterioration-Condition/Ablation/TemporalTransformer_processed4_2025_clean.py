from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

import TemporalTransformer_processed4_2025 as experiment


experiment.OUTPUT = (Path.cwd() / "tt_original_outputs" / "processed_4workbook_v4" / "model_data")
original_load = experiment.load_processed


def load_without_ambiguous_tunnels():
    raw = pd.concat(
        [pd.read_excel(experiment.ROOT / name) for name in experiment.FILES],
        ignore_index=True,
    )
    raw["Tunnel Key"] = raw["Tunnel Number"].map(experiment.core.tunnel_key)
    conflicts = raw.groupby(["Data Year", "Tunnel Key"])["Tunnel Condition"].nunique()
    ambiguous = sorted({str(key) for _, key in conflicts[conflicts.gt(1)].index})
    data, profile, quality = original_load()
    excluded_rows = int(data["Tunnel Key"].isin(ambiguous).sum())
    data = data[~data["Tunnel Key"].isin(ambiguous)].copy()
    quality = pd.concat(
        [
            quality,
            pd.DataFrame(
                [
                    {"Check": "Ambiguous tunnel identifiers excluded", "Value": len(ambiguous)},
                    {"Check": "Rows excluded for ambiguous identifiers", "Value": excluded_rows},
                    {"Check": "Final valid rows", "Value": len(data)},
                ]
            ),
        ],
        ignore_index=True,
    )
    experiment.AMBIGUOUS_KEYS = ambiguous
    return data, profile, quality


experiment.load_processed = load_without_ambiguous_tunnels


if __name__ == "__main__":
    experiment.main()
    method_path = experiment.OUTPUT / "method.json"
    method = json.loads(method_path.read_text(encoding="utf-8"))
    method["duplicate_policy"] = (
        "Exclude every identifier with contradictory state labels. For remaining "
        "same-year duplicate rows, keep the most complete row."
    )
    method["ambiguous_tunnel_keys_excluded"] = experiment.AMBIGUOUS_KEYS
    method_path.write_text(json.dumps(method, ensure_ascii=False, indent=2), encoding="utf-8")
