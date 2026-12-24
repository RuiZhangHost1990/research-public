import argparse
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score


YEARS = (2023, 2024, 2025)
BLUE, ORANGE, INK, GRID = "#215C88", "#BC611F", "#18222B", "#E4E9EF"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "font.size": 10.5,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.8,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.grid": False,
    "xtick.color": INK,
    "ytick.color": INK,
    "savefig.dpi": 450,
    "savefig.facecolor": "white",
})


def load_scores(source):
    table = pd.read_csv(source / "predictions_all_years.csv", dtype={"id": "string"})
    expected = json.loads((source / "results.json").read_text(encoding="utf-8"))
    summary = {}
    for year in YEARS:
        df = table.loc[table.year.eq(year)]
        assert len(df) == 412 and df.id.nunique() == 412 and df.fallback.sum() == 5
        y = df.actual.to_numpy()
        previous = df.previous.to_numpy()
        prediction = df.predicted.to_numpy()
        changed = y != previous
        model_correct = prediction == y
        persistence_correct = ~changed
        paired_difference = model_correct.astype(np.int8) - persistence_correct
        changed_correct = int((model_correct & changed).sum())
        stable_error = int((~model_correct & ~changed).sum())
        assert int(paired_difference.sum()) == changed_correct - stable_error
        n = len(df)
        resampled = np.random.default_rng(20261124 + year).choice(paired_difference, size=(10_000, n))
        lower, upper = np.percentile(resampled.mean(axis=1) * 100, [2.5, 97.5])
        result = {
            "n": n,
            "fusion_correct": int(model_correct.sum()),
            "fusion_accuracy_pct": float(100 * model_correct.mean()),
            "fusion_macro_f1_pct": float(100 * f1_score(y, prediction, labels=[1, 2, 3, 4], average="macro", zero_division=0)),
            "fusion_mae_grade_units": float(np.abs(prediction - y).mean()),
            "persistence_correct": int(persistence_correct.sum()),
            "persistence_accuracy_pct": float(100 * persistence_correct.mean()),
            "persistence_macro_f1_pct": float(100 * f1_score(y, previous, labels=[1, 2, 3, 4], average="macro", zero_division=0)),
            "change_n": int(changed.sum()),
            "change_prevalence_pct": float(100 * changed.mean()),
            "stable_n": int((~changed).sum()),
            "changed_exact": changed_correct,
            "changed_exact_pct": 100 * changed_correct / int(changed.sum()),
            "stable_false_alarms": stable_error,
            "stable_far_pct": 100 * stable_error / int((~changed).sum()),
            "net_correct_vs_persistence": changed_correct - stable_error,
            "gain_pp": 100 * float(paired_difference.mean()),
            "ci_low_pp": float(lower),
            "ci_high_pp": float(upper),
            "mcnemar_exact_p": float(binomtest(changed_correct, changed_correct + stable_error, p=0.5).pvalue),
            "mean_tvt_weight_pct": float(df.tvt_weight.mean() * 100),
        }
        assert result["fusion_correct"] == expected[str(year)]["correct"]
        assert np.isclose(result["fusion_macro_f1_pct"], expected[str(year)]["macro_f1"] * 100)
        assert result["changed_exact"] == expected[str(year)]["exact_changed"]
        assert result["stable_false_alarms"] == expected[str(year)]["stability_false_alarms"]
        summary[str(year)] = result
    return summary


def format_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=3)


def performance(r, output):
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 2.85))
    fig.subplots_adjust(left=.10, right=.98, bottom=.15, top=.75, wspace=.39)
    names = ("(a) Overall accuracy", "(b) Macro-F1")
    metrics = ("accuracy_pct", "macro_f1_pct")
    for panel, (ax, title, metric) in enumerate(zip(axes, names, metrics)):
        model = [r[str(y)][f"fusion_{metric}"] for y in YEARS]
        past = [r[str(y)][f"persistence_{metric}"] for y in YEARS]
        ax.set_title(title, loc="left", pad=8)
        ax.plot(YEARS, model, color=BLUE, marker="o", linewidth=2.05, label="TVT–RCEAL")
        ax.plot(YEARS, past, color=ORANGE, marker="s", linestyle="--", linewidth=1.8, label="Persistence")
        for x, a, b in zip(YEARS, model, past):
            model_offset = 7 if a > b else -13
            ax.annotate(f"{a:.2f}", (x, a), xytext=(0, model_offset), textcoords="offset points",
                        ha="center", va="center", color=BLUE, fontsize=9.3, weight="bold")
            ax.annotate(f"{b:.2f}", (x, b), xytext=(0, -13 if a > b else 7), textcoords="offset points",
                        ha="center", va="center", color=ORANGE, fontsize=9)
        ax.set(xlim=(2022.66, 2025.34), ylim=(73.5, 99), xticks=YEARS)
        ax.set_ylabel("%")
        ax.yaxis.set_major_locator(MultipleLocator(5))
        ax.grid(axis="y", color=GRID, linewidth=.7)
        format_axes(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc="upper center", bbox_to_anchor=(.52, .993),
               frameon=False, handletextpad=.55, columnspacing=1.7)
    fig.savefig(output / "fig6.png")
    plt.close(fig)


def paired_differences(r, output):
    fig, ax = plt.subplots(figsize=(7.8, 2.7))
    fig.subplots_adjust(left=.115, right=.96, bottom=.24, top=.8)
    rows = np.arange(len(YEARS))[::-1]
    ax.axvline(0, color="#59636D", linestyle="--", linewidth=1.0)
    ax.text(1.66, .99, "Gain [95% CI], pp", transform=ax.get_xaxis_transform(), fontsize=10.1,
            weight="bold", va="bottom")
    ax.text(5.05, .99, "Exact p", transform=ax.get_xaxis_transform(), fontsize=10.1,
            weight="bold", va="bottom")
    for year, row in zip(YEARS, rows):
        d = r[str(year)]
        gain, low, high = d["gain_pp"], d["ci_low_pp"], d["ci_high_pp"]
        ax.errorbar(gain, row, xerr=np.array([[gain-low], [high-gain]]), color=BLUE, marker="o",
                    markersize=6, elinewidth=1.85, capsize=4, zorder=3)
        ax.text(1.66, row - .27, f"{gain:+.2f} [{low:+.2f}, {high:+.2f}]", fontsize=10.0,
                ha="left", va="center", bbox={"facecolor":"white","edgecolor":"none","pad":1.2})
        ax.text(5.05, row - .27, f"{d['mcnemar_exact_p']:.3f}", fontsize=10.0, va="center")
    ax.set(xlim=(-3.25, 6.1), ylim=(-.62, 2.63), yticks=rows, yticklabels=YEARS,
           xlabel="Accuracy difference from persistence (percentage points)")
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.grid(axis="y", color=GRID, linewidth=.65)
    format_axes(ax)
    fig.savefig(output / "fig7.png")
    plt.close(fig)


def decomposition(r, output):
    fig, axes = plt.subplots(1, 3, figsize=(8.25, 2.66))
    fig.subplots_adjust(left=.075, right=.985, bottom=.19, top=.81, wspace=.48)
    for ax, title, rate, count, group, color, top, step in (
        (axes[0], "(a) Exact changed grade", "changed_exact_pct", "changed_exact", "change_n", BLUE, 23, 5),
        (axes[1], "(b) Stable false alarms", "stable_far_pct", "stable_false_alarms", "stable_n", ORANGE, 3.0, 1),
    ):
        x = np.arange(3)
        vals = [r[str(year)][rate] for year in YEARS]
        ax.bar(x, vals, color=color, width=.62)
        for i, year in enumerate(YEARS):
            d = r[str(year)]
            ax.annotate(f"{d[count]}/{d[group]}", (i, vals[i]), textcoords="offset points",
                        xytext=(0, 3.5), ha="center", va="bottom", color=color, fontsize=9.3, weight="bold")
        ax.set(title=title, xticks=x, xticklabels=YEARS, ylim=(0, top), ylabel="Rate (%)")
        ax.yaxis.set_major_locator(MultipleLocator(step))
        ax.grid(axis="y", color=GRID, linewidth=.7)
        format_axes(ax)
    ax = axes[2]
    net = [r[str(y)]["net_correct_vs_persistence"] for y in YEARS]
    ax.bar(np.arange(3), net, width=.62, color=[BLUE if x >= 0 else ORANGE for x in net])
    ax.axhline(0, color=INK, linewidth=.9)
    for i, val in enumerate(net):
        ax.annotate(f"{val:+d}", (i, val), textcoords="offset points", xytext=(0, 4 if val > 0 else -4),
                    ha="center", va="bottom" if val > 0 else "top", weight="bold", fontsize=9.6)
    ax.set(title="(c) Net correct vs. persistence", xticks=np.arange(3), xticklabels=YEARS, ylim=(-8, 15),
           ylabel="Tunnels")
    ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.grid(axis="y", color=GRID, linewidth=.7)
    format_axes(ax)
    fig.savefig(output / "fig8.png")
    plt.close(fig)


def build(source, output):
    result = load_scores(source)
    performance(result, output)
    paired_differences(result, output)
    decomposition(result, output)
    (output / "core_figures_summary.json").write_text(
        json.dumps({"bootstrap": {"replicates": 10000, "seed_rule": "20261124 + target_year", "unit": "paired tunnel",
                                  "interval": "2.5th and 97.5th percentiles"}, "years": result}, indent=2) + "\n",
        encoding="utf-8",
    )

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate chapter 4 statistics and figures 6 to 8.")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    build(args.predictions, args.output)
