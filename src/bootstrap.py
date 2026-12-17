"""Recompute the original paired bootstrap intervals from saved per-row counts."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default="runs/bootstrap")
    args = parser.parse_args()
    source = Path(args.results)
    OUTPUT_DIR = Path(args.out)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    baseline_results = json.loads((source/"baseline_results.json").read_text())
    ablation_results = json.loads((source/"ablation_2500_results.json").read_text())
    main_results = json.loads((source/"main_5000_results.json").read_text())

    BOOTSTRAP_ITERATIONS = 5000
    BOOTSTRAP_SEED = 42

    TYPES = ["PER", "ORG", "LOC", "overall"]
    METRIC_NAMES = ["precision", "recall", "f1"]

    bootstrap_experiments = {
        "Baseline": baseline_results,
        "LoRA-2500": ablation_results,
        "LoRA-5000": main_results
    }


    def row_count_array(results):

        counts = np.asarray([
            [
                row[entity_type]
                for entity_type in TYPES[:3]
            ]
            for row in results["row_statistics"]
        ], dtype=np.int64)

        overall = counts.sum(axis=1, keepdims=True)

        return np.concatenate(
            [counts, overall],
            axis=1
        )


    def metrics_from_counts(counts):

        tp, fp, fn = np.moveaxis(counts, -1, 0)

        precision = np.divide(
            tp, tp + fp,
            out=np.zeros_like(tp, dtype=float),
            where=(tp + fp) != 0
        )

        recall = np.divide(
            tp, tp + fn,
            out=np.zeros_like(tp, dtype=float),
            where=(tp + fn) != 0
        )

        f1 = np.divide(
            2 * tp, 2 * tp + fp + fn,
            out=np.zeros_like(tp, dtype=float),
            where=(2 * tp + fp + fn) != 0
        )

        return np.stack(
            [precision, recall, f1],
            axis=-1
        )


    count_arrays = {
        name: row_count_array(result)
        for name, result in bootstrap_experiments.items()
    }

    rng = np.random.default_rng(BOOTSTRAP_SEED)

    bootstrap_scores = {
        name: [] for name in count_arrays
    }

    N = len(baseline_results["row_statistics"])
    assert all(len(a)==N for a in count_arrays.values())

    # Resample in chunks to reduce RAM usage.
    for start in tqdm(
        range(0, BOOTSTRAP_ITERATIONS, 100),
        desc="Bootstrap resampling"
    ):

        size = min(
            100,
            BOOTSTRAP_ITERATIONS - start
        )

        indices = rng.integers(
            0, N,
            size=(size, N)
        )

        for name, array in count_arrays.items():

            sampled_counts = array[
                indices
            ].sum(axis=1)

            bootstrap_scores[name].append(
                metrics_from_counts(sampled_counts)
            )

    bootstrap_scores = {
        name: np.concatenate(scores, axis=0)
        for name, scores in bootstrap_scores.items()
    }


    def confidence_interval(values):

        lower, upper = np.percentile(
            values, [2.5, 97.5]
        )

        return [float(lower), float(upper)]


    confidence_intervals = {}
    ci_table = []

    for name, scores in bootstrap_scores.items():

        confidence_intervals[name] = {}

        for i, entity_type in enumerate(TYPES):

            confidence_intervals[name][entity_type] = {
                metric: confidence_interval(scores[:, i, j])
                for j, metric in enumerate(METRIC_NAMES)
            }

            lower, upper = (
                confidence_intervals[name][entity_type]["f1"]
            )

            ci_table.append({
                "Model": name,
                "Entity": entity_type,
                "F1 (%)": (
                    bootstrap_experiments[name]
                    ["metrics"][entity_type]["f1"] * 100
                ),
                "95% CI Lower (%)": lower * 100,
                "95% CI Upper (%)": upper * 100
            })

    print(pd.DataFrame(ci_table).round(2))

    paired_comparisons = {}

    for reference in ["Baseline", "LoRA-2500"]:

        reference_scores = bootstrap_scores[
            reference
        ][:, 3, 2]

        main_scores = bootstrap_scores[
            "LoRA-5000"
        ][:, 3, 2]

        differences = main_scores - reference_scores

        lower, upper = confidence_interval(differences)

        observed_gain = (
            main_results["metrics"]["overall"]["f1"]
            - bootstrap_experiments[
                reference
            ]["metrics"]["overall"]["f1"]
        )

        paired_comparisons[reference] = {
            "observed_gain": observed_gain,
            "95_percent_ci": [lower, upper],
            "excludes_zero": (
                lower > 0 or upper < 0
            ),
            "supports_positive_gain": lower > 0
        }

        print(f"\nLoRA-5000 versus {reference}")

        print(
            f"Observed improvement: "
            f"{observed_gain * 100:+.2f} percentage points"
        )

        print(
            f"95% paired confidence interval: "
            f"[{lower * 100:.2f}, {upper * 100:.2f}]"
        )

        print(
            "Supports positive improvement:",
            lower > 0
        )


    bootstrap_report = {
        "iterations": BOOTSTRAP_ITERATIONS,
        "seed": BOOTSTRAP_SEED,
        "resampling_unit": "test sentence row",
        "confidence_level": 0.95,
        "confidence_intervals": confidence_intervals,
        "paired_comparisons": paired_comparisons
    }

    with open(
        OUTPUT_DIR / "bootstrap_results.json",
        "w"
    ) as file:

        json.dump(bootstrap_report, file, indent=2)

    pd.DataFrame(ci_table).to_csv(
        OUTPUT_DIR / "confidence_intervals.csv",
        index=False
    )

    print("\nBootstrap results saved.")

if __name__ == "__main__":
    main()
