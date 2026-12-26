"""Standalone Base TVT for NTI one-year-ahead forecasting (A0)."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "TVT/data"
WEIGHTS = ROOT / "TVT-checkpoint"
YEARS = (2023, 2024, 2025)
SEEDS = tuple(range(20260923, 20260928))
EPOCHS = 10


def verify(paths=None):
    manifest = json.loads((ROOT / "TVT/sha256.json").read_text(encoding="utf-8"))
    files = list(manifest) if paths is None else [p.relative_to(ROOT).as_posix() for p in paths]
    for name in files:
        path = ROOT / name
        if not path.is_file():
            raise FileNotFoundError(name)
        payload = path.read_bytes()
        if name == "README.md":
            payload = payload.replace(b"\r\n", b"\n")
        if hashlib.sha256(payload).hexdigest() != manifest[name]:
            raise ValueError(f"File missing or changed: {name}")
    return len(files)


def probabilities(directory, year, seeds, dim):
    import numpy as np
    suffix = "_direction" if dim == 3 else ""
    files = [directory / f"{year}_A0_{seed}{suffix}.npy" for seed in seeds]
    values = np.stack([np.load(p, allow_pickle=False) for p in files])
    if values.shape != (len(seeds), 412, dim) or not np.isfinite(values).all():
        raise ValueError("Invalid output dimensions or non-finite probabilities")
    if (values < 0).any() or not np.allclose(values.sum(-1), 1., rtol=0, atol=1e-6):
        raise ValueError("Invalid probability distribution")
    return values.mean(axis=0)


def score(year, ids, last, pred):
    import numpy as np
    # Scoring is deliberately separate from prediction.
    src = DATA / f"{year}_labels.npz"
    verify([src])
    with np.load(src, allow_pickle=False) as labels:
        np.testing.assert_array_equal(ids, labels["test_ids"])
        actual = labels["test_y"]
    matrix = np.zeros((4, 4), dtype=np.int64)
    np.add.at(matrix, (actual - 1, pred - 1), 1)
    den = matrix.sum(0) + matrix.sum(1)
    f1 = np.divide(2 * matrix.diagonal(), den, out=np.zeros(4), where=den > 0)
    correct = actual == pred
    changed = actual != last
    return [year, len(ids), int(correct.sum()), f"{100*correct.mean():.2f}", f"{100*f1.mean():.2f}",
            int((correct & changed).sum()), int((~correct & ~changed).sum())]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("check", "infer", "train"))
    cli.add_argument("--years", type=int, choices=YEARS, nargs="+", default=list(YEARS))
    cli.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    cli.add_argument("--output", type=Path, help="New output directory")
    cli.add_argument("--weights", type=Path, help="Override weights using a previous training output")
    cli.add_argument("--predict-only", action="store_true", help="Do not load the target-year labels")
    args = cli.parse_args()
    if args.action == "check":
        print(f"Verified {verify()} files with SHA-256.")
        return
    if args.weights and args.action != "infer":
        cli.error("--weights applies to infer only")
    if len(set(args.years)) != len(args.years):
        cli.error("Each year should be listed once")
    output = args.output or ROOT / "runs" / args.action
    if output.exists():
        cli.error(f"Choose a new --output path. Already exists: {output}")
    import engine
    import numpy as np
    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        cli.error("CUDA is unavailable. Use --device cpu.")
    output.mkdir(parents=True)
    summaries = []
    for year in args.years:
        verify([DATA / f"{year}.npz", DATA / f"{year}.json"])
        with np.load(DATA / f"{year}.npz", allow_pickle=False) as fold:
            ids = fold["test_ids"]
            last = fold["test_last"]
            fallback = fold["test_fallback"].astype(bool)
            if len(set(ids)) != 412 or fallback.sum() != 5 or fold["train_outcome_years"].max() >= year:
                raise ValueError("Unexpected cohort or training cutoff")
        dest = output / str(year)
        dest.mkdir()
        if args.action == "train":
            for seed in SEEDS:
                print("Trained", *engine.fit((year, seed, dest, args.device, EPOCHS)), flush=True)
        else:
            weights = (args.weights or WEIGHTS) / str(year)
            if not args.weights:
                verify([weights / f"{year}_A0_{s}.{ext}" for s in SEEDS for ext in ("pt", "json")])
            engine.infer_year(year, SEEDS, EPOCHS, weights, dest, args.device)
        pmf = probabilities(dest, year, SEEDS, 4)
        direction = probabilities(dest, year, SEEDS, 3)
        np.testing.assert_array_equal(pmf[fallback], np.eye(4)[last[fallback] - 1])
        np.testing.assert_array_equal(direction[fallback, 1], np.ones(fallback.sum()))
        pred = pmf.argmax(1) + 1
        with (dest / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["tunnel_key", "last_grade", "fallback", "predicted_grade",
                             "p1", "p2", "p3", "p4", "q_improve", "q_stable", "q_deteriorate"])
            for i, key in enumerate(ids):
                writer.writerow([key, last[i], int(fallback[i]), pred[i], *pmf[i], *direction[i]])
        if not args.predict_only:
            row = score(year, ids, last, pred)
            summaries.append(row)
            print(f"{year}  {row[2]}/{row[1]}  accuracy {row[3]}%  macro-F1 {row[4]}%")
    if summaries:
        with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["year", "n", "correct", "accuracy_pct", "macro_f1_pct",
                             "exact_changed", "stable_false_alarms"])
            writer.writerows(summaries)
    print("Output", output.resolve())


if __name__ == "__main__":
    main()
