"""Combine evaluated results and draw the three annual comparisons."""

import csv
import json
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


YEARS = ('2023', '2024', '2025')
BASELINES = ('LogReg', 'KNN', 'DT', 'SVM', 'RF', 'XGB', 'CATB', 'GBDT', 'MLP', 'ResNet', 'FTT', 'TabPFN', 'RME', 'CME')
MODELS = (*BASELINES, 'Persistence', 'TT-ordinal', 'TVT', 'TVT+RHAL', 'TVT–RCEAL')
def reconcile(source, core, ablation):
    combined = {year: {} for year in YEARS}
    with source.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            year, model = row["year"], row["method"]
            if row["view"] == "forecast_full" and year in combined and model in BASELINES:
                if int(row["N"]) != 412 or model in combined[year]:
                    raise ValueError(f"Expected one 412-record result for {year}, {model}.")
                scores = tuple(100 * float(row[k]) for k in ("accuracy_mean_pmf", "macro_f1_mean_pmf"))
                if not np.isfinite(scores).all() or any(v < 0 or v > 100 for v in scores):
                    raise ValueError(f"Invalid scores for {year}, {model}.")
                combined[year][model] = scores
    for year in YEARS:
        summary = core[year]
        combined[year]["Persistence"] = (summary["persistence_accuracy_pct"], summary["persistence_macro_f1_pct"])
        for arm, label in (("TT", "TT-ordinal"), ("TVT", "TVT"), ("TVT_RHAL", "TVT+RHAL")):
            record = ablation[arm][year]
            if record["total"] != 412:
                raise ValueError(f"Expected 412 records for {year}, {label}.")
            combined[year][label] = tuple(100 * record[k] for k in ("accuracy", "macro_f1"))
        combined[year]["TVT–RCEAL"] = (summary["fusion_accuracy_pct"], summary["fusion_macro_f1_pct"])
        missing = set(MODELS).difference(combined[year])
        if missing:
            raise ValueError(f"Missing baseline results for {year}: {sorted(missing)}")
    return combined


def plot(year, results, output):
    ordered = sorted(MODELS, key=lambda model: -results[model][0])
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
                         'font.size': 10.4, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#344557', 'text.color': '#1b2a38', 'xtick.color': '#344557',
                         'ytick.color': '#1b2a38', 'axes.linewidth': .65, 'hatch.linewidth': .6})
    fig, axes = plt.subplots(1, 2, figsize=(7.35, 6.60), sharey=True)
    fig.subplots_adjust(left=.177, right=.981, top=.933, bottom=.080, wspace=.15)
    y = np.arange(len(ordered))
    for metric, (ax, label, base, highlight) in enumerate(zip(
            axes, ('Overall accuracy (%)', 'Macro-F1 (%)'), ('#bdcbd8', '#e1c8a8'), ('#19537c', '#9d4b1c'))):
        ax.set_title(label, fontsize=12, fontweight='bold', pad=8)
        ax.set_xlim(0, 108)
        ax.set_ylim(len(ordered) - .45, -.65)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_axisbelow(True)
        ax.grid(True, axis='x', color='#e0e6ed', linewidth=.55)
        ax.tick_params('x', length=2.5, labelsize=9.3, pad=3)
        ax.tick_params('y', length=0, pad=6, labelsize=10.9)
        for i, model in enumerate(ordered):
            value = results[model][metric]
            featured = model == 'TVT–RCEAL'
            persistence = model == 'Persistence'
            ax.barh(i, value, height=.66, color=highlight if featured else ('#f6f7f8' if persistence else base),
                    edgecolor='#626d7a' if persistence else 'none', linewidth=.75, hatch='////' if persistence else None)
            ax.text(value + 1.8, i, f'{value:.2f}', va='center', ha='left', fontsize=9.25,
                    color=highlight if featured else '#253746', fontweight='bold' if featured else 'normal')
    axes[0].set_yticks(y, ordered)
    axes[1].tick_params(axis='y', labelleft=False)
    for label in axes[0].get_yticklabels():
        if label.get_text() == 'TVT–RCEAL':
            label.set_fontweight('bold')
            label.set_color('#19537c')
    fig.savefig(output / f'benchmark_{year}.png', dpi=320, facecolor='white')
    plt.close(fig)


def build(baseline_csv, core, ablation, output):
    comparison = reconcile(baseline_csv, core, ablation)
    for year, scores in comparison.items():
        plot(year, scores, output)
    (output / "benchmark_44.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate the companion plots for Tables 8 to 10 from scored predictions.")
    parser.add_argument("--baselines", type=Path, required=True)
    parser.add_argument("--core", type=Path, required=True)
    parser.add_argument("--ablation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    core = json.loads(args.core.read_text(encoding="utf-8"))["years"]
    ablation = json.loads(args.ablation.read_text(encoding="utf-8"))
    build(args.baselines, core, ablation, args.output)
