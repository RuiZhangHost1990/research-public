"""Replay or train the temporal controls and branch ablation in Chapter 4."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[1]
BUNDLE = PACKAGE / "bundle"
FOLDS = BUNDLE / "data" / "tvt"
TT_ARCHIVE = HERE / "archive" / "tt"
TVT_ARCHIVE = HERE / "archive" / "tvt"
YEARS = (2023, 2024, 2025)
SEEDS = tuple(range(20260923, 20260928))
EPOCHS = 10
ARMS = {"A0": "TVT", "R3": "TVT_RHAL", "A2": "TVT_no_temporal_change"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_file(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def verify_packaged_inputs(years):
    manifest = read_json(HERE / "manifest.json")
    for name, expected in manifest["archive_sha256"].items():
        verify_file(HERE / name, expected)
    for year in years:
        for name in (f"{year}.npz", f"{year}.json", f"{year}_labels.npz"):
            verify_file(FOLDS / name, manifest["shared_input_sha256"][name])
    for name, expected in manifest["tvt_source_sha256"].items():
        verify_file(BUNDLE / "model_code" / name, expected)


def scores(pmf, actual, last):
    predicted = pmf.argmax(axis=1) + 1
    confusion = np.zeros((4, 4), dtype=int)
    np.add.at(confusion, (actual - 1, predicted - 1), 1)
    diagonal = np.diag(confusion)
    denominator = confusion.sum(axis=0) + confusion.sum(axis=1)
    f1 = np.divide(2 * diagonal, denominator, out=np.zeros(4), where=denominator > 0)
    changed = actual != last
    right = actual == predicted
    return dict(
        correct=int(right.sum()), total=len(actual), accuracy=float(right.mean()), macro_f1=float(f1.mean()),
        exact_changed=int((right & changed).sum()), changed_total=int(changed.sum()),
        stability_false_alarms=int((~right & ~changed).sum()), stable_total=int((~changed).sum()),
        confusion=confusion.tolist(),
    )


def check_probabilities(pmf, fallback, last):
    if pmf.shape != (412, 4) or not np.isfinite(pmf).all() or pmf.min() < 0:
        raise ValueError("Expected 412 finite four-grade predictive distributions")
    np.testing.assert_allclose(pmf.sum(1), 1., rtol=0., atol=2e-6)
    if fallback is not None:
        np.testing.assert_array_equal(pmf[fallback], np.eye(4)[last[fallback] - 1])


def check_direction_probabilities(path, fallback):
    direction = np.load(path, allow_pickle=False)
    if direction.shape != (412, 3) or not np.isfinite(direction).all() or direction.min() < 0:
        raise ValueError(f"Invalid three-direction probabilities: {path}")
    np.testing.assert_allclose(direction.sum(1), 1., rtol=0., atol=2e-6)
    np.testing.assert_array_equal(direction[fallback], np.tile([0., 1., 0.], (fallback.sum(), 1)))


def load_fusion(year, results):
    source = results / f"{year}_fused_before_scoring.npz"
    verify_file(source, read_json(results / f"{year}_freeze_receipt.json")["sha256"])
    with np.load(source, allow_pickle=False) as final:
        ids, last, fallback, pmf = (final[name] for name in ("ids", "last", "fallback", "probabilities"))
    with np.load(FOLDS / f"{year}_labels.npz", allow_pickle=False) as label, np.load(
        FOLDS / f"{year}.npz", allow_pickle=False,
    ) as fold:
        np.testing.assert_array_equal(ids, label["test_ids"])
        actual = label["test_y"]
        for key, values in (("test_ids", ids), ("test_last", last), ("test_fallback", fallback)):
            np.testing.assert_array_equal(fold[key], values)
    if len(set(ids)) != 412 or fallback.sum() != 5:
        raise ValueError(f"Unexpected matched cohort in {year}")
    check_probabilities(pmf, fallback, last)
    return ids, actual, last, fallback, pmf


def load_tt(directory, year, ids, actual, last, fallback):
    path = directory / f"{year}.json"
    archive = read_json(path)
    window = f"2018-{year - 1}"
    details = [row for row in archive["details"] if row["Window"] == window]
    details_by_id = {row["Tunnel Key"]: row for row in details}
    if len(details) != 412 or set(details_by_id) != set(ids):
        raise ValueError(f"TT run does not match the thesis cohort: {path}")
    rows = [details_by_id[i] for i in ids]
    np.testing.assert_array_equal(actual, [row["Actual"] for row in rows])
    np.testing.assert_array_equal(last, [row["Persistence"] for row in rows])
    pmf = np.array([[row[f"P{k}"] for k in range(1, 5)] for row in rows])
    np.testing.assert_array_equal(pmf.argmax(1) + 1, [row["Transformer"] for row in rows])
    raw = scores(pmf, actual, last)
    specification = next(row for row in archive["summary"] if row["Window"] == window)
    np.testing.assert_allclose(
        [raw["accuracy"], raw["macro_f1"]],
        [specification["Accuracy"], specification["Macro F1"]], rtol=0., atol=1e-15,
    )
    changed_fallback = int((pmf[fallback].argmax(1) + 1 != last[fallback]).sum())
    pmf[fallback] = np.eye(4)[last[fallback] - 1]
    check_probabilities(pmf, fallback, last)
    seeds = [row["Seed"] for row in archive["seeds"] if row["Window"] == window]
    info = dict(
        history=window, config="TT-ordinal", seeds=seeds,
        original_correct=raw["correct"], original_macro_f1=raw["macro_f1"],
        changed_fallback_predictions=changed_fallback, n_train=specification["Training Samples"],
        features=specification["Features"], epochs=specification["Epochs"], device="CPU",
        source=path.name, source_sha256=archive.get("source_sha256", digest(path)),
    )
    return pmf, info


def load_tvt(directory, year, arm, last, fallback):
    if directory.resolve() == TVT_ARCHIVE.resolve():
        seeds, epochs = SEEDS, EPOCHS
    else:
        plan = read_json(directory / "run_plan.json")
        seeds, epochs = plan["seeds"], plan["epochs"]
        if year not in plan["years"]:
            raise ValueError(f"No training run for {year}: {directory}")
    files = [directory / f"{year}_{arm}_{seed}.npy" for seed in seeds]
    recs = [read_json(path.with_suffix(".json")) for path in files]
    for record, seed in zip(recs, seeds):
        if (record["year"], record["arm"], record["seed"]) != (year, arm, seed) or len(record["epochs"]) != epochs:
            raise ValueError(f"Inconsistent {year} {arm} run record for seed {seed}")
    distributions = [np.load(path, allow_pickle=False) for path in files]
    for path, prob in zip(files, distributions):
        check_probabilities(prob, fallback, last)
        check_direction_probabilities(path.with_name(f"{path.stem}_direction.npy"), fallback)
    pmf = np.mean(distributions, axis=0)
    if any((r["n_train"], r["parameters"]) != (recs[0]["n_train"], recs[0]["parameters"]) for r in recs):
        raise ValueError(f"Inconsistent training dimensions in {year} {arm}")
    info = dict(
        history=f"2018-{year - 1}", seeds=list(seeds), epochs=epochs,
        n_train=recs[0]["n_train"], parameters=recs[0]["parameters"],
        device=sorted({r["device"] for r in recs}), torch=sorted({r["torch"] for r in recs}),
        archive_arm=arm, files=[p.name for p in files],
    )
    return pmf, info


def replay(args):
    verify_packaged_inputs(args.years)
    report = {name: {} for name in ("TT", *ARMS.values(), "Fusion")}
    rows = []
    for year in args.years:
        ids, actual, last, fallback, final = load_fusion(year, args.fusion_results)
        all_pmfs = {"Fusion": (final, {}), "TT": load_tt(args.tt_results, year, ids, actual, last, fallback)}
        for arm, method in ARMS.items():
            all_pmfs[method] = load_tvt(args.tvt_results, year, arm, last, fallback)
        for method, (pmf, metadata) in all_pmfs.items():
            report[method][str(year)] = {**scores(pmf, actual, last), **metadata}
            for i, predicted in enumerate(pmf.argmax(1) + 1):
                rows.append(dict(
                    year=year, model=method, tunnel_id=ids[i], actual=actual[i], previous=last[i],
                    fallback=bool(fallback[i]), prediction=predicted,
                    **{f"p_grade{grade + 1}": pmf[i, grade] for grade in range(4)},
                ))

    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "ablation.json", report)
    with (args.output / "ablation_predictions.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for model, results in report.items():
        for year, row in results.items():
            print(f"{model:8s} {year}: {row['correct']}/412, OA={row['accuracy']:.6f}, Macro-F1={row['macro_f1']:.6f}")


def train(args):
    verify_packaged_inputs(args.years)
    if args.kind in ("tvt", "all") and args.device == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable; choose --device cpu or use a CUDA-enabled environment.")
    args.output.mkdir(parents=True, exist_ok=False)
    plan = dict(
        years=args.years, seeds=args.seeds, epochs=args.epochs, kind=args.kind,
        tvt_device=args.device, tt_threads=args.tt_threads,
    )
    write_json(args.output / "run_plan.json", plan)
    if args.kind in ("tt", "all"):
        from tt_train import fit_years
        directory = args.output / "tt"
        directory.mkdir()
        for year, result in fit_years(args.years, args.seeds, args.epochs, args.tt_threads, directory):
            write_json(directory / f"{year}.json", result)
    if args.kind in ("tvt", "all"):
        from concurrent.futures import ProcessPoolExecutor
        from tvt_train import fit
        directory = args.output / "tvt"
        directory.mkdir()
        jobs = [
            (year, arm, seed, str(directory), args.device, args.epochs)
            for year in args.years for arm in ARMS for seed in args.seeds
        ]
        if args.workers == 1:
            for job in jobs:
                print("TVT training completed:", *fit(job), flush=True)
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for result in pool.map(fit, jobs):
                    print("TVT training completed:", *result, flush=True)
        write_json(directory / "run_plan.json", plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    replay_parser = sub.add_parser("replay", help="Score Table 11 and the separate A2 branch ablation")
    replay_parser.add_argument("--fusion-results", type=Path, default=PACKAGE / "results")
    replay_parser.add_argument("--tt-results", type=Path, default=TT_ARCHIVE)
    replay_parser.add_argument("--tvt-results", type=Path, default=TVT_ARCHIVE)
    train_parser = sub.add_parser("train", help="Fit TT-ordinal and the A0, R3 and A2 TVT arms")
    train_parser.add_argument("--kind", choices=("tt", "tvt", "all"), default="all")
    train_parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="TVT device; TT runs on CPU")
    train_parser.add_argument("--tt-threads", type=int, default=8)
    train_parser.add_argument("--workers", type=int, default=1, help="Parallel TVT fits")
    train_parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    train_parser.add_argument("--epochs", type=int, default=EPOCHS)
    for command in (train_parser, replay_parser):
        command.add_argument("--years", nargs="+", type=int, choices=YEARS, default=list(YEARS))
        command.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    if len(args.years) != len(set(args.years)):
        parser.error("List each year once")
    if args.action == "train":
        if min(args.epochs, args.workers, args.tt_threads) < 1:
            parser.error("Epochs, workers and TT threads must be positive")
        if len(args.seeds) != len(set(args.seeds)):
            parser.error("List each seed once")
        train(args)
    else:
        replay(args)


if __name__ == "__main__":
    main()
