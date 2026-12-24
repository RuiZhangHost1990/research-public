"""Summarize frozen per-seed predictions and compare model variants on paired tunnels."""
from scipy.special import rel_entr
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score

from run_ablation import ARMS, EPOCHS, HERE, SEEDS, YEARS


def score(y, p, last):
    d = p.argmax(1) + 1
    changed = y != last
    correct = d == y
    return {
        "accuracy": float(correct.mean()),
        "macro_f1": float(f1_score(y, d, labels=[1, 2, 3, 4], average="macro", zero_division=0)),
        "ordinal_mae": float(np.abs(d-y).mean()),
        "changed_exact": float(correct[changed].mean()),
        "stable_false": float((d[~changed] != last[~changed]).mean()),
        "changed_correct": int(correct[changed].sum()),
        "stable_false_count": int((d[~changed] != last[~changed]).sum()),
        "improvement_recall": float((d[y<last] < last[y<last]).mean()),
        "deterioration_recall": float((d[y>last] > last[y>last]).mean()),
    }


def score_direction(y, p, last, q, supported):
    codes = np.arange(1, 5)[None,:]
    pi = np.column_stack([(p*(codes<last[:,None])).sum(1), (p*(codes==last[:,None])).sum(1),
                          (p*(codes>last[:,None])).sum(1)])
    q = q[supported]
    pi = pi[supported]
    midpoint = (q + pi)/2
    actual_direction = np.sign(y[supported]-last[supported]) + 1
    return {"direction_head_acc": float((q.argmax(1)==actual_direction).mean()),
            "direction_disagreement": float((q.argmax(1)!=pi.argmax(1)).mean()),
            "direction_js": float((.5 * (rel_entr(q,midpoint)+rel_entr(pi,midpoint)).sum(1)).mean())}


def csv_write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    root = HERE / "runs"
    per_seed, summaries, paired, predictions = [], [], [], []
    manifest = json.loads((root / "INPUTS.json").read_text())
    for name, expected in manifest.items():
        path = HERE / name if name.endswith(".py") else HERE / "folds" / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, name
    for year in YEARS:
        with np.load(HERE / "folds" / f"{year}.npz", allow_pickle=False) as fold:
            last, ids = fold["test_last"], fold["test_ids"]
            fallback = fold["test_fallback"]
        label_file = HERE / "folds" / f"{year}_labels.npz"
        fold_metadata = json.loads((HERE / "folds" / f"{year}.json").read_text(encoding="utf-8-sig"))
        assert hashlib.sha256(label_file.read_bytes()).hexdigest() == fold_metadata["scoring_npz_sha256"]
        with np.load(label_file, allow_pickle=False) as labels:
            y = labels["test_y"]
            np.testing.assert_array_equal(ids, labels["test_ids"])
        assert len(y) == len(set(ids.tolist())) == 412 and fallback.sum() == 5
        pool = {}
        for arm in ARMS:
            scores = []
            probs = []
            params = set()
            directions = []
            for seed in SEEDS:
                stem = root / f"{year}_{arm}_{seed}"
                p = np.load(stem.with_suffix(".npy"), allow_pickle=False)
                rec = json.loads(stem.with_suffix(".json").read_text())
                assert (rec["year"], rec["arm"], rec["seed"]) == (year, arm, seed)
                assert len(rec["epochs"]) == EPOCHS
                assert p.shape == (len(y), 4) and np.isfinite(p).all() and np.allclose(p.sum(1), 1., atol=1e-6)
                assert np.array_equal(p[fallback], np.eye(4)[last[fallback]-1])
                if arm != "B3":
                    q = np.load(stem.with_name(stem.name + "_direction.npy"), allow_pickle=False)
                    assert q.shape == (len(y), 3) and np.isfinite(q).all() and np.allclose(q.sum(1), 1., atol=1e-6)
                    directions.append(q)
                params.add(rec["parameters"])
                s = score(y, p, last)
                per_seed.append({"year": year, "arm": arm, "seed": seed, **s})
                scores.append(s)
                probs.append(p)
            assert len(params) == 1
            p = np.mean(probs, axis=0)
            pool[arm] = p
            summaries.append({"year": year, "arm": arm, "n": len(y), "changed_n": int((y != last).sum()),
                              "stable_n": int((y == last).sum()), "n_train": rec["n_train"],
                              "parameters": params.pop(), **score(y, p, last),
                              **(score_direction(y, p, last, np.mean(directions, axis=0), ~fallback) if directions else
                                 dict.fromkeys(("direction_head_acc", "direction_disagreement", "direction_js"))),
                              **{k+"_seed_mean": float(np.mean([s[k] for s in scores])) for k in scores[0]},
                              **{k+"_seed_sd": float(np.std([s[k] for s in scores], ddof=1)) for k in scores[0]}})
            for n, ident in enumerate(ids):
                predictions.append({"year": year, "arm": arm, "tunnel_id": ident, "actual": y[n],
                                    "last": last[n], "fallback": int(fallback[n]), "prediction": p[n].argmax()+1,
                                    **{f"p_grade{k+1}": p[n,k] for k in range(4)}})
        contrasts = [(arm, "A0") for arm in ARMS]
        contrasts += [("B3","B2"), ("R3","R1"), ("R3","R2")]
        resample = np.random.default_rng(20261116 + year).integers(len(y), size=(10000, len(y)))
        for arm, reference in contrasts:
            pred = pool[arm].argmax(1) + 1
            ref_ok = pool[reference].argmax(1) + 1 == y
            pair_diff = (pred == y).astype(np.int8) - ref_ok
            lo, hi = np.quantile(pair_diff[resample].mean(1), [.025, .975])
            wins = int((pair_diff == 1).sum())
            losses = int((pair_diff == -1).sum())
            paired.append({"year": year, "arm": arm, "reference": reference, "diff_pp": 100*float(pair_diff.mean()),
                           "ci_lower_pp": 100*float(lo), "ci_upper_pp": 100*float(hi), "wins": wins, "losses": losses,
                           "mcnemar_p": float(binomtest(wins, wins+losses).pvalue) if wins+losses else 1.})
    for name, rows in (("seed_scores", per_seed), ("results", summaries), ("paired", paired), ("predictions", predictions)):
        csv_write(HERE / f"{name}.csv", rows)
    (HERE/"results.json").write_text(json.dumps({"runs": len(per_seed), "results": summaries, "paired": paired},
                                             indent=2, allow_nan=False), encoding="utf-8")
    print(f"Verified {len(per_seed)} fits across {len(summaries)} model/year combinations")


if __name__ == "__main__":
    main()


