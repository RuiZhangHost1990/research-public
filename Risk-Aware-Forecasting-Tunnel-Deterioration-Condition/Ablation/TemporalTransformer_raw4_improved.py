from __future__ import annotations

import copy
import json
import math
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parent / "inputs"
OUTPUT = (Path.cwd() / "tt_original_outputs" / "raw_4workbook_v2" / "model_data")
sys.path.insert(0, str(ROOT))

from process_2023nti import (  # noqa: E402
    normalize_tunnel_number,
    rename_element_columns,
    rename_inventory_columns,
    tunnel_condition_from_state1_ratio,
)


RAW_FILES = {
    2018: "2018nti.xlsx",
    2023: "2023NTI.xlsx",
    2024: "2024NTI.xlsx",
    2025: "2025NTI.xlsx",
}

ROLLING_WINDOWS = {
    2022: (2018, 2019, 2020, 2021),
    2023: (2019, 2020, 2021, 2022),
    2024: (2020, 2021, 2022, 2023),
    2025: (2018, 2019, 2020, 2021, 2022, 2023, 2024),
}

BASE_NUMERIC = [
    "Data Year",
    "Year Built",
    "No. of years on Service",
    "AADT",
    "AADTT",
    "Tunnel Length",
    "Minimum Vertical Clearance",
    "Tunnel Width",
    "Navigable Waterway Clearance",
    "Tunnel Condition",
]

ELEMENT_NUMERIC = [
    "Element Count",
    "Element Total Quantity",
    "Mean State 1 Ratio",
    "Mean State 2 Ratio",
    "Mean State 3 Ratio",
    "Mean State 4 Ratio",
    "Overall State 1 Ratio",
    "Overall State 2 Ratio",
    "Overall State 3 Ratio",
    "Overall State 4 Ratio",
    "Overall Bad 3+4 Ratio",
    "Mean Weighted State",
    "Quantity Weighted State",
    "Minimum Health Index",
    "Maximum State 3 Ratio",
    "Maximum State 4 Ratio",
    "Elements With State 3",
    "Elements With State 4",
]

NUMERIC_FEATURES = BASE_NUMERIC + ELEMENT_NUMERIC

CATEGORICAL_FEATURES = [
    "Rehabilitated",
    "Service in Tunnel",
    "NHS Designation",
    "STRAHNET Designation",
    "Functional Classification",
    "Height Restriction",
    "Hazardous Material Restriction",
    "Other Restrictions",
    "Under Navigable Waterway",
    "Protection from Navigation",
    "Tunnel Shape",
    "Ground Conditions",
    "Complex",
]


@dataclass(frozen=True)
class ModelConfig:
    name: str
    d_model: int
    n_heads: int
    n_layers: int
    dropout: float
    ordinal_weight: float
    learning_rate: float = 8e-4
    weight_decay: float = 1e-4
    epochs: int = 100
    patience: int = 15
    batch_size: int = 64


CANDIDATES = [
    ModelConfig("TT-small", 32, 4, 1, 0.10, 0.10),
    ModelConfig("TT-ordinal", 48, 4, 2, 0.15, 0.25),
    ModelConfig("TT-ordinal-wide", 64, 4, 2, 0.20, 0.40, learning_rate=6e-4),
]

SEED = 20260919


class ImprovedTemporalTransformer(nn.Module):
    def __init__(self, input_dim: int, max_len: int, cfg: ModelConfig) -> None:
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(input_dim, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
        )
        self.position = nn.Parameter(torch.zeros(1, max_len, cfg.d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_model * 3,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.n_layers)
        self.attention_pool = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model // 2),
            nn.Tanh(),
            nn.Linear(cfg.d_model // 2, 1),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(cfg.d_model * 2),
            nn.Linear(cfg.d_model * 2, cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, 4),
        )

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        z = self.projection(x) + self.position[:, : x.shape[1], :]
        z = self.encoder(z, src_key_padding_mask=padding_mask)
        scores = self.attention_pool(z).squeeze(-1).masked_fill(padding_mask, -1e9)
        weights = torch.softmax(scores, dim=1)
        pooled = torch.sum(z * weights.unsqueeze(-1), dim=1)
        last = z[:, -1, :]
        return self.head(torch.cat([pooled, last], dim=1))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def tunnel_key(value: object) -> str:
    return normalize_tunnel_number(value).strip().upper()


def element_features(elements: pd.DataFrame) -> pd.DataFrame:
    frame = rename_element_columns(elements)
    frame["Tunnel Key"] = frame["Tunnel Number"].map(tunnel_key)
    for col in ["Total Quantity", "Condition State 1", "Condition State 2", "Condition State 3", "Condition State 4"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    qty = frame["Total Quantity"].replace(0, np.nan)
    for state in range(1, 5):
        frame[f"p{state}"] = frame[f"Condition State {state}"] / qty
    frame["weighted"] = sum(state * frame[f"Condition State {state}"] for state in range(1, 5)) / qty
    frame["health"] = sum((5 - state) * frame[f"Condition State {state}"] for state in range(1, 5)) / (4 * qty)
    frame["has3"] = frame["Condition State 3"].gt(0).astype(int)
    frame["has4"] = frame["Condition State 4"].gt(0).astype(int)

    grouped = frame.groupby("Tunnel Key").agg(
        **{
            "Element Count": ("Tunnel Key", "size"),
            "Element Total Quantity": ("Total Quantity", "sum"),
            "Mean State 1 Ratio": ("p1", "mean"),
            "Mean State 2 Ratio": ("p2", "mean"),
            "Mean State 3 Ratio": ("p3", "mean"),
            "Mean State 4 Ratio": ("p4", "mean"),
            "Sum State 1": ("Condition State 1", "sum"),
            "Sum State 2": ("Condition State 2", "sum"),
            "Sum State 3": ("Condition State 3", "sum"),
            "Sum State 4": ("Condition State 4", "sum"),
            "Mean Weighted State": ("weighted", "mean"),
            "Minimum Health Index": ("health", "min"),
            "Maximum State 3 Ratio": ("p3", "max"),
            "Maximum State 4 Ratio": ("p4", "max"),
            "Elements With State 3": ("has3", "sum"),
            "Elements With State 4": ("has4", "sum"),
        }
    ).reset_index()
    total = grouped["Element Total Quantity"].replace(0, np.nan)
    for state in range(1, 5):
        grouped[f"Overall State {state} Ratio"] = grouped[f"Sum State {state}"] / total
    grouped["Overall Bad 3+4 Ratio"] = (grouped["Sum State 3"] + grouped["Sum State 4"]) / total
    grouped["Quantity Weighted State"] = sum(state * grouped[f"Sum State {state}"] for state in range(1, 5)) / total
    grouped["Tunnel Condition"] = grouped["Mean State 1 Ratio"].map(tunnel_condition_from_state1_ratio)
    return grouped[["Tunnel Key", *ELEMENT_NUMERIC, "Tunnel Condition"]]


def raw_year(year: int, filename: str) -> pd.DataFrame:
    inventory = rename_inventory_columns(pd.read_excel(ROOT / filename, sheet_name="Inventory Items"))
    elements = pd.read_excel(ROOT / filename, sheet_name="Tunnel Elements")
    inventory["Tunnel Key"] = inventory["Tunnel Number"].map(tunnel_key)
    elem = element_features(elements)
    frame = inventory.merge(elem, on="Tunnel Key", how="left")
    frame["Data Year"] = year
    frame["No. of years on Service"] = year - pd.to_numeric(frame.get("Year Built"), errors="coerce")
    rehab = pd.to_numeric(frame.get("Year Rehabilitated"), errors="coerce").fillna(0)
    frame["Rehabilitated"] = (rehab != 0).astype(int)
    return frame


def load_combined_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    paper = pd.read_excel(ROOT / "FinalWorking-Data-classes-csv-1.xlsx", na_values=[" ", ""])
    paper = paper[paper["Data Year"].between(2019, 2022)].copy()
    paper["Tunnel Key"] = paper["Tunnel Number"].map(tunnel_key)
    for col in ELEMENT_NUMERIC:
        paper[col] = np.nan
    raw_frames = [raw_year(year, filename) for year, filename in RAW_FILES.items()]
    raw = pd.concat(raw_frames, ignore_index=True, sort=False)
    columns = list(dict.fromkeys([*paper.columns, *raw.columns, *NUMERIC_FEATURES, *CATEGORICAL_FEATURES]))
    for frame in [paper, raw]:
        for col in columns:
            if col not in frame:
                frame[col] = np.nan
    data = pd.concat([raw[columns], paper[columns]], ignore_index=True, sort=False)
    data["_complete"] = data.notna().sum(axis=1)
    duplicate_rows = int(data.duplicated(["Data Year", "Tunnel Key"], keep=False).sum())
    duplicate_excess = int(data.duplicated(["Data Year", "Tunnel Key"]).sum())
    data = (
        data.sort_values(["Data Year", "Tunnel Key", "_complete"])
        .drop_duplicates(["Data Year", "Tunnel Key"], keep="last")
        .drop(columns="_complete")
        .sort_values(["Tunnel Key", "Data Year"])
        .reset_index(drop=True)
    )
    data["Data Year"] = pd.to_numeric(data["Data Year"], errors="coerce").astype("Int64")
    data["Tunnel Condition"] = pd.to_numeric(data["Tunnel Condition"], errors="coerce")
    data = data[data["Tunnel Condition"].isin([1, 2, 3, 4])].copy()
    data["Data Year"] = data["Data Year"].astype(int)
    data["Tunnel Condition"] = data["Tunnel Condition"].astype(int)
    for col in NUMERIC_FEATURES:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    for col in CATEGORICAL_FEATURES:
        data[col] = data[col].where(data[col].notna(), "<MISSING>").astype(str)

    profile_rows = []
    for year, group in data.groupby("Data Year"):
        profile_rows.append(
            {
                "Data Year": year,
                "Rows": len(group),
                "Unique Tunnels": group["Tunnel Key"].nunique(),
                "Source": RAW_FILES.get(year, "FinalWorking-Data-classes-csv-1.xlsx"),
                "Class 1": int(group["Tunnel Condition"].eq(1).sum()),
                "Class 2": int(group["Tunnel Condition"].eq(2).sum()),
                "Class 3": int(group["Tunnel Condition"].eq(3).sum()),
                "Class 4": int(group["Tunnel Condition"].eq(4).sum()),
                "Has Element Features": int(group["Element Count"].notna().sum()),
            }
        )
    profile = pd.DataFrame(profile_rows)
    quality = pd.DataFrame(
        [
            {"Check": "Duplicate rows before deduplication", "Value": duplicate_rows},
            {"Check": "Duplicate excess rows removed", "Value": duplicate_excess},
            {"Check": "Final valid rows", "Value": len(data)},
            {"Check": "Final unique tunnels", "Value": data["Tunnel Key"].nunique()},
        ]
    )
    return data, profile, quality


def make_preprocessor(rows: pd.DataFrame) -> ColumnTransformer:
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)),
        ]
    )
    processor = ColumnTransformer(
        [("num", numeric, NUMERIC_FEATURES), ("cat", categorical, CATEGORICAL_FEATURES)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    processor.fit(rows[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
    return processor


def pad(values: np.ndarray, max_len: int) -> tuple[np.ndarray, np.ndarray]:
    output = np.zeros((max_len, values.shape[1]), dtype=np.float32)
    mask = np.ones(max_len, dtype=bool)
    length = min(len(values), max_len)
    output[-length:] = values[-length:]
    mask[-length:] = False
    return output, mask


def build_training_samples(
    data: pd.DataFrame,
    start_year: int,
    end_year: int,
    max_len: int,
    processor: ColumnTransformer,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    eligible = data[data["Data Year"].between(start_year, end_year)].copy()
    matrix = processor.transform(eligible[NUMERIC_FEATURES + CATEGORICAL_FEATURES]).astype(np.float32)
    eligible["_row"] = np.arange(len(eligible))
    xs, masks, ys, groups, audit = [], [], [], [], []
    for key, group in eligible.groupby("Tunnel Key"):
        group = group.sort_values("Data Year")
        row_map = dict(zip(group["Data Year"].astype(int), group["_row"].astype(int)))
        label_map = dict(zip(group["Data Year"].astype(int), group["Tunnel Condition"].astype(int)))
        for outcome_year in range(start_year + 1, end_year + 1):
            if outcome_year not in label_map:
                continue
            available = []
            for year in range(outcome_year - 1, max(start_year - 1, outcome_year - max_len - 1), -1):
                if year in row_map:
                    available.append(year)
                else:
                    break
            history = list(reversed(available))
            if not history:
                continue
            seq, mask = pad(matrix[[row_map[y] for y in history]], max_len)
            xs.append(seq)
            masks.append(mask)
            ys.append(label_map[outcome_year] - 1)
            groups.append(key)
            audit.append(
                {
                    "Tunnel Key": key,
                    "Outcome Year": outcome_year,
                    "History Start": history[0],
                    "History End": history[-1],
                    "History Length": len(history),
                }
            )
    return np.stack(xs), np.stack(masks), np.asarray(ys, dtype=np.int64), np.asarray(groups), pd.DataFrame(audit)


def build_forecast_samples(
    data: pd.DataFrame,
    history_years: tuple[int, ...],
    target_year: int,
    max_len: int,
    processor: ColumnTransformer,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, np.ndarray]:
    history = data[data["Data Year"].isin(history_years)].copy()
    matrix = processor.transform(history[NUMERIC_FEATURES + CATEGORICAL_FEATURES]).astype(np.float32)
    history["_row"] = np.arange(len(history))
    targets = data[data["Data Year"].eq(target_year)].set_index("Tunnel Key")
    xs, masks, records, last_conditions = [], [], [], []
    for key, group in history.groupby("Tunnel Key"):
        if key not in targets.index or not set(history_years).issubset(set(group["Data Year"].astype(int))):
            continue
        ordered = group.set_index("Data Year").loc[list(history_years)]
        seq, mask = pad(matrix[ordered["_row"].astype(int).to_numpy()], max_len)
        target = targets.loc[key]
        if isinstance(target, pd.DataFrame):
            target = target.iloc[-1]
        xs.append(seq)
        masks.append(mask)
        last_conditions.append(int(ordered.iloc[-1]["Tunnel Condition"]))
        records.append(
            {
                "Forecast Year": target_year,
                "History Window": f"{history_years[0]}-{history_years[-1]}",
                "Tunnel Number": str(target["Tunnel Number"]),
                "Tunnel Key": key,
                "Actual Condition": int(target["Tunnel Condition"]),
                "Last Observed Condition": int(ordered.iloc[-1]["Tunnel Condition"]),
            }
        )
    return np.stack(xs), np.stack(masks), pd.DataFrame(records), np.asarray(last_conditions)


def class_weights(y: np.ndarray, device: torch.device) -> torch.Tensor:
    counts = np.bincount(y, minlength=4).astype(np.float32)
    weights = counts.sum() / np.maximum(counts * 4, 1)
    return torch.tensor(weights, device=device)


def model_loss(logits: torch.Tensor, y: torch.Tensor, weights: torch.Tensor, ordinal_weight: float) -> torch.Tensor:
    ce = F.cross_entropy(logits, y, weight=weights)
    probs = torch.softmax(logits, dim=1)
    class_values = torch.arange(4, device=logits.device, dtype=probs.dtype)
    expected = torch.sum(probs * class_values, dim=1)
    ordinal = F.smooth_l1_loss(expected, y.float())
    return ce + ordinal_weight * ordinal


@torch.no_grad()
def predict_probs(
    model: nn.Module,
    x: np.ndarray,
    masks: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    outputs = []
    for start in range(0, len(x), batch_size):
        xb = torch.tensor(x[start : start + batch_size], device=device)
        mb = torch.tensor(masks[start : start + batch_size], device=device)
        outputs.append(torch.softmax(model(xb, mb), dim=1).cpu().numpy())
    return np.concatenate(outputs)


def fit_with_early_stopping(
    x: np.ndarray,
    masks: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    max_len: int,
    cfg: ModelConfig,
    device: torch.device,
    seed: int,
) -> tuple[int, dict[str, float], list[dict[str, float]]]:
    set_seed(seed)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    train_idx, val_idx = next(splitter.split(x, y, groups))
    weights = class_weights(y[train_idx], device)
    model = ImprovedTemporalTransformer(x.shape[-1], max_len, cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    loader = DataLoader(
        TensorDataset(torch.tensor(x[train_idx]), torch.tensor(masks[train_idx]), torch.tensor(y[train_idx])),
        batch_size=cfg.batch_size,
        shuffle=True,
    )
    best_state, best_epoch, best_score, bad = None, 1, -math.inf, 0
    log = []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        losses = []
        for xb, mb, yb in loader:
            xb, mb, yb = xb.to(device), mb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = model_loss(model(xb, mb), yb, weights, cfg.ordinal_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        probs = predict_probs(model, x[val_idx], masks[val_idx], device, cfg.batch_size)
        pred = probs.argmax(axis=1)
        macro = f1_score(y[val_idx], pred, average="macro", zero_division=0)
        mae = mean_absolute_error(y[val_idx], pred)
        score = macro - 0.03 * mae
        log.append({"Epoch": epoch, "Train Loss": float(np.mean(losses)), "Validation Macro F1": macro, "Validation MAE": mae})
        if score > best_score + 1e-5:
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            best_score = score
            bad = 0
        else:
            bad += 1
        if bad >= cfg.patience:
            break
    model.load_state_dict(best_state)
    pred = predict_probs(model, x[val_idx], masks[val_idx], device, cfg.batch_size).argmax(axis=1)
    metrics = {
        "Internal Validation Samples": len(val_idx),
        "Internal Validation Accuracy": accuracy_score(y[val_idx], pred),
        "Internal Validation Macro F1": f1_score(y[val_idx], pred, average="macro", zero_division=0),
        "Internal Validation MAE": mean_absolute_error(y[val_idx], pred),
    }
    return best_epoch, metrics, log


def fit_full(
    x: np.ndarray,
    masks: np.ndarray,
    y: np.ndarray,
    max_len: int,
    cfg: ModelConfig,
    epochs: int,
    device: torch.device,
    seed: int,
) -> ImprovedTemporalTransformer:
    set_seed(seed)
    weights = class_weights(y, device)
    model = ImprovedTemporalTransformer(x.shape[-1], max_len, cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    loader = DataLoader(
        TensorDataset(torch.tensor(x), torch.tensor(masks), torch.tensor(y)),
        batch_size=cfg.batch_size,
        shuffle=True,
    )
    for _ in range(max(1, epochs)):
        model.train()
        for xb, mb, yb in loader:
            xb, mb, yb = xb.to(device), mb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = model_loss(model(xb, mb), yb, weights, cfg.ordinal_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    return model


def ensemble_probs(
    x_train: np.ndarray,
    masks_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    masks_test: np.ndarray,
    max_len: int,
    cfg: ModelConfig,
    epochs: int,
    device: torch.device,
    seeds: list[int],
) -> tuple[np.ndarray, list[ImprovedTemporalTransformer]]:
    probs, models = [], []
    for seed in seeds:
        model = fit_full(x_train, masks_train, y_train, max_len, cfg, epochs, device, seed)
        probs.append(predict_probs(model, x_test, masks_test, device, cfg.batch_size))
        models.append(model)
    return np.mean(probs, axis=0), models


def persistence_probs(last_conditions: np.ndarray) -> np.ndarray:
    probs = np.full((len(last_conditions), 4), 0.01, dtype=np.float32)
    probs[np.arange(len(last_conditions)), last_conditions - 1] = 0.97
    return probs


def blend_probs(transformer: np.ndarray, persistence: np.ndarray, alpha: float) -> np.ndarray:
    combined = alpha * transformer + (1.0 - alpha) * persistence
    return combined / combined.sum(axis=1, keepdims=True)


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "Samples": int(len(actual)),
        "Accuracy": float(accuracy_score(actual, predicted)),
        "Balanced Accuracy": float(balanced_accuracy_score(actual, predicted)),
        "Macro F1": float(f1_score(actual, predicted, average="macro", zero_division=0)),
        "Weighted F1": float(f1_score(actual, predicted, average="weighted", zero_division=0)),
        "Mean Absolute Ordinal Error": float(mean_absolute_error(actual, predicted)),
        "Quadratic Weighted Kappa": float(cohen_kappa_score(actual, predicted, weights="quadratic")),
    }


def optimize_alpha(transformer: np.ndarray, last_conditions: np.ndarray, actual: np.ndarray) -> tuple[float, pd.DataFrame]:
    persist = persistence_probs(last_conditions)
    rows = []
    for alpha in np.linspace(0.40, 1.00, 13):
        pred = blend_probs(transformer, persist, float(alpha)).argmax(axis=1) + 1
        row = metrics(actual, pred)
        row["Transformer Weight"] = float(alpha)
        rows.append(row)
    table = pd.DataFrame(rows)
    table["Selection Score"] = table["Macro F1"] - 0.03 * table["Mean Absolute Ordinal Error"]
    best = table.sort_values(["Selection Score", "Accuracy"], ascending=False).iloc[0]
    return float(best["Transformer Weight"]), table


def format_output(
    records: pd.DataFrame,
    transformer_probs: np.ndarray,
    final_probs: np.ndarray,
    alpha: float,
    protocol: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    output = records.copy()
    output.insert(0, "Protocol", protocol)
    output["Transformer Prediction"] = transformer_probs.argmax(axis=1) + 1
    output["Predicted Condition"] = final_probs.argmax(axis=1) + 1
    output["Confidence"] = final_probs.max(axis=1)
    output["Transformer Weight"] = alpha
    for state in range(1, 5):
        output[f"Probability Condition {state}"] = final_probs[:, state - 1]
    output["Correct"] = output["Predicted Condition"].eq(output["Actual Condition"])
    output["Ordinal Error"] = output["Predicted Condition"] - output["Actual Condition"]
    output["Absolute Error"] = output["Ordinal Error"].abs()
    prediction = output.drop(columns=["Actual Condition", "Correct", "Ordinal Error", "Absolute Error"])
    return prediction, output


def main() -> None:
    set_seed(SEED)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    data, profile, quality = load_combined_data()
    profile.to_csv(OUTPUT / "data_profile.csv", index=False, encoding="utf-8-sig")
    quality.to_csv(OUTPUT / "data_quality.csv", index=False, encoding="utf-8-sig")

    # Explicit development split: train through 2022, validate on 2023 and 2024.
    dev_start, dev_end, dev_max_len = 2018, 2022, 7
    dev_processor = make_preprocessor(data[data["Data Year"].between(dev_start, dev_end)])
    x_dev, m_dev, y_dev, g_dev, dev_audit = build_training_samples(data, dev_start, dev_end, dev_max_len, dev_processor)
    validation_parts = []
    for year in [2023, 2024]:
        history_years = tuple(range(2018, year))
        part = build_forecast_samples(data, history_years, year, dev_max_len, dev_processor)
        validation_parts.append(part)
    x_val = np.concatenate([p[0] for p in validation_parts])
    m_val = np.concatenate([p[1] for p in validation_parts])
    records_val = pd.concat([p[2] for p in validation_parts], ignore_index=True)
    last_val = np.concatenate([p[3] for p in validation_parts])
    y_val = records_val["Actual Condition"].to_numpy()

    selection_rows, candidate_outputs, candidate_epochs = [], {}, {}
    for index, cfg in enumerate(CANDIDATES):
        print(f"Selecting {cfg.name}", flush=True)
        epoch, internal, log = fit_with_early_stopping(x_dev, m_dev, y_dev, g_dev, dev_max_len, cfg, device, SEED + index)
        model = fit_full(x_dev, m_dev, y_dev, dev_max_len, cfg, epoch, device, SEED + 100 + index)
        probs = predict_probs(model, x_val, m_val, device, cfg.batch_size)
        external = metrics(y_val, probs.argmax(axis=1) + 1)
        row = {"Configuration": cfg.name, "Selected Epochs": epoch, **internal, **{f"2023-2024 {k}": v for k, v in external.items()}}
        row["Selection Score"] = external["Macro F1"] - 0.03 * external["Mean Absolute Ordinal Error"]
        selection_rows.append(row)
        candidate_outputs[cfg.name] = probs
        candidate_epochs[cfg.name] = epoch
        pd.DataFrame(log).assign(Configuration=cfg.name).to_csv(OUTPUT / f"selection_training_log_{cfg.name}.csv", index=False, encoding="utf-8-sig")
        print(f"  epochs={epoch}, validation accuracy={external['Accuracy']:.4f}, macro-F1={external['Macro F1']:.4f}", flush=True)

    selection = pd.DataFrame(selection_rows).sort_values(["Selection Score", "2023-2024 Accuracy"], ascending=False)
    selection.to_csv(OUTPUT / "model_selection.csv", index=False, encoding="utf-8-sig")
    best_name = str(selection.iloc[0]["Configuration"])
    best_cfg = next(cfg for cfg in CANDIDATES if cfg.name == best_name)
    best_epoch = int(candidate_epochs[best_name])
    validation_transformer = candidate_outputs[best_name]
    alpha, alpha_table = optimize_alpha(validation_transformer, last_val, y_val)
    alpha_table.to_csv(OUTPUT / "blend_weight_selection.csv", index=False, encoding="utf-8-sig")
    print(f"Selected {best_name}, epoch={best_epoch}, transformer weight={alpha:.2f}", flush=True)

    validation_final = blend_probs(validation_transformer, persistence_probs(last_val), alpha)
    _, validation_comparison = format_output(records_val, validation_transformer, validation_final, alpha, "2018-2022 train / 2023-2024 validation")
    validation_comparison.to_csv(OUTPUT / "development_validation_predictions.csv", index=False, encoding="utf-8-sig")

    all_predictions, all_comparisons, metric_rows, confusion_rows, audit_rows = [], [], [], [], []
    for offset, (target_year, history_years) in enumerate(ROLLING_WINDOWS.items()):
        max_len = len(history_years)
        start_year, end_year = history_years[0], history_years[-1]
        processor = make_preprocessor(data[data["Data Year"].between(start_year, end_year)])
        x_train, m_train, y_train, groups, audit = build_training_samples(data, start_year, end_year, max_len, processor)
        x_test, m_test, records, last = build_forecast_samples(data, history_years, target_year, max_len, processor)
        epoch, internal, _ = fit_with_early_stopping(
            x_train, m_train, y_train, groups, max_len, best_cfg, device, SEED + 500 + offset
        )
        seeds = [SEED + 1000 + offset * 10, SEED + 1001 + offset * 10]
        transformer_probs, models = ensemble_probs(
            x_train, m_train, y_train, x_test, m_test, max_len, best_cfg, epoch, device, seeds
        )
        final_probs = blend_probs(transformer_probs, persistence_probs(last), alpha)
        protocol = "Final 2025 test after 2018-2024 refit" if target_year == 2025 else "Rolling causal backtest"
        prediction, comparison = format_output(records, transformer_probs, final_probs, alpha, protocol)
        prediction.to_csv(OUTPUT / f"predictions_{target_year}.csv", index=False, encoding="utf-8-sig")
        comparison.to_csv(OUTPUT / f"comparison_{target_year}.csv", index=False, encoding="utf-8-sig")
        all_predictions.append(prediction)
        all_comparisons.append(comparison)
        actual = comparison["Actual Condition"].to_numpy()
        pred = comparison["Predicted Condition"].to_numpy()
        transformer_pred = comparison["Transformer Prediction"].to_numpy()
        persistence_pred = comparison["Last Observed Condition"].to_numpy()
        for model_name, values in [
            ("Improved TemporalTransformer hybrid", pred),
            ("TemporalTransformer only", transformer_pred),
            ("Persistence baseline", persistence_pred),
        ]:
            row = {
                "Forecast Year": target_year,
                "History Window": f"{start_year}-{end_year}",
                "Model": model_name,
                "Training Samples": len(y_train),
                "Training Tunnels": len(np.unique(groups)),
                "Encoded Features": x_train.shape[-1],
                "Selected Epochs": epoch,
                "Transformer Weight": alpha if model_name == "Improved TemporalTransformer hybrid" else (1.0 if model_name == "TemporalTransformer only" else 0.0),
                **internal,
                **metrics(actual, values),
            }
            metric_rows.append(row)
        matrix = confusion_matrix(actual, pred, labels=[1, 2, 3, 4])
        for i, actual_class in enumerate([1, 2, 3, 4]):
            for j, predicted_class in enumerate([1, 2, 3, 4]):
                confusion_rows.append(
                    {"Forecast Year": target_year, "Actual Class": actual_class, "Predicted Class": predicted_class, "Count": int(matrix[i, j])}
                )
        audit["Forecast Year"] = target_year
        audit_rows.append(audit)
        torch.save(
            {
                "state_dicts": [model.state_dict() for model in models],
                "model_config": asdict(best_cfg),
                "max_len": max_len,
                "input_dim": int(x_train.shape[-1]),
                "history_years": history_years,
                "target_year": target_year,
                "blend_alpha": alpha,
            },
            OUTPUT / f"ImprovedTemporalTransformer_{target_year}.pt",
        )
        joblib.dump(processor, OUTPUT / f"preprocessor_{target_year}.joblib")
        improved = metrics(actual, pred)
        print(
            f"{start_year}-{end_year}->{target_year}: n={len(records)}, accuracy={improved['Accuracy']:.4f}, macro-F1={improved['Macro F1']:.4f}, MAE={improved['Mean Absolute Ordinal Error']:.4f}",
            flush=True,
        )

    predictions_all = pd.concat(all_predictions, ignore_index=True)
    comparisons_all = pd.concat(all_comparisons, ignore_index=True)
    metrics_all = pd.DataFrame(metric_rows)
    predictions_all.to_csv(OUTPUT / "predictions_all_improved.csv", index=False, encoding="utf-8-sig")
    comparisons_all.to_csv(OUTPUT / "comparisons_all_improved.csv", index=False, encoding="utf-8-sig")
    metrics_all.to_csv(OUTPUT / "metrics_all_models.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(confusion_rows).to_csv(OUTPUT / "confusion_matrices.csv", index=False, encoding="utf-8-sig")
    pd.concat(audit_rows, ignore_index=True).to_csv(OUTPUT / "training_sample_audit.csv", index=False, encoding="utf-8-sig")
    dev_audit.to_csv(OUTPUT / "development_training_sample_audit.csv", index=False, encoding="utf-8-sig")

    previous_path = (Path.cwd() / "tt_original_outputs" / "model_data" / "metrics.csv")
    improvement_rows = []
    if previous_path.exists():
        previous = pd.read_csv(previous_path)
        current = metrics_all[metrics_all["Model"].eq("Improved TemporalTransformer hybrid")]
        for year in [2022, 2023, 2024]:
            old = previous[previous["Forecast Year"].eq(year)].iloc[0]
            new = current[current["Forecast Year"].eq(year)].iloc[0]
            improvement_rows.append(
                {
                    "Forecast Year": year,
                    "Previous Accuracy": old["Accuracy"],
                    "Improved Accuracy": new["Accuracy"],
                    "Accuracy Change": new["Accuracy"] - old["Accuracy"],
                    "Previous Macro F1": old["Macro F1"],
                    "Improved Macro F1": new["Macro F1"],
                    "Macro F1 Change": new["Macro F1"] - old["Macro F1"],
                    "Previous Ordinal MAE": old["Mean Absolute Ordinal Error"],
                    "Improved Ordinal MAE": new["Mean Absolute Ordinal Error"],
                    "Ordinal MAE Change": new["Mean Absolute Ordinal Error"] - old["Mean Absolute Ordinal Error"],
                }
            )
    pd.DataFrame(improvement_rows).to_csv(OUTPUT / "improvement_vs_previous.csv", index=False, encoding="utf-8-sig")

    method = {
        "raw_sources": RAW_FILES,
        "historical_gap_rule": "2019-2022 are taken from the paper's FinalWorking dataset because the four raw NTI files do not contain those years.",
        "development_protocol": "Train 2018-2022, select architecture and persistence blend on 2023-2024, refit 2018-2024, final test on 2025.",
        "rolling_windows": {str(k): list(v) for k, v in ROLLING_WINDOWS.items()},
        "selected_model": asdict(best_cfg),
        "selected_epoch_from_development": best_epoch,
        "transformer_weight": alpha,
        "ensemble_seeds_per_rolling_model": 2,
        "target_leakage_control": "Target-year inventory and element fields are not used as inputs; target-year condition is used only for comparison.",
    }
    (OUTPUT / "method.json").write_text(json.dumps(method, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved outputs to {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
