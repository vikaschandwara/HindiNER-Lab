"""Verify saved experiment artifacts offline; optionally re-score against the upstream ZIP."""
import argparse
import ast
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from .common import ENTITY_TYPES, read_jsonl, load_test, download_archive, sentence_key
from .scorer import parse_prediction, score_predictions, calculate_metrics, entity_counter

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = [
    ("baseline", "baseline_predictions.jsonl"),
    ("ablation_2500", "ablation_predictions.jsonl"),
    ("main_5000", "../predictions.jsonl")
]

def verify(root=ROOT, archive=None, full=False, data_dir=None):
    results = root / "results"
    gold = None
    if full or archive:
        gold, test_stats = load_test(archive or download_archive())
        assert test_stats == {"repaired_bio_rows": 7, "empty_sentences": 3}
    gold_counts_reference = None
    saved = {}
    for name, predfile in EXPERIMENTS:
        raw = read_jsonl(results / f"{name}_raw.jsonl")
        predictions = read_jsonl(results / predfile)
        report = json.loads((results / f"{name}_results.json").read_text())
        assert len(raw) == len(predictions) == len(report["row_statistics"]) == 867
        assert [r["row_id"] for r in raw] == list(range(867))
        parsed = [parse_prediction(r["raw_output"]) for r in raw]
        assert sum(p is None for p in parsed) == report["invalid_json_count"]
        assert [p if p is not None else {"entities": []} for p in parsed] == predictions
        for prediction, counts in zip(predictions, report["row_statistics"]):
            for label in ENTITY_TYPES:
                tp, fp, fn = counts[label]
                assert min(tp, fp, fn) >= 0
                assert tp + fp == sum(entity_counter(prediction, label).values())
        gold_counts = [[row[t][0] + row[t][2] for t in sorted(ENTITY_TYPES)] for row in report["row_statistics"]]
        if gold_counts_reference is None:
            gold_counts_reference = gold_counts
        else:
            assert gold_counts == gold_counts_reference
        aggregate = {label: [sum(row[label][i] for row in report["row_statistics"]) for i in range(3)] for label in ENTITY_TYPES}
        for label, values in aggregate.items():
            assert calculate_metrics(*values) == report["metrics"][label]
        total = [sum(values[i] for values in aggregate.values()) for i in range(3)]
        assert calculate_metrics(*total) == report["metrics"]["overall"]
        if gold is not None:
            scored = score_predictions(gold, [r["raw_output"] for r in raw])
            for field in ["metrics","invalid_json_count","invalid_json_rate","row_statistics"]:
                assert scored[field] == report[field], (name, field)
        saved[name] = (raw, report)
        print(f"{name}: verified 867 raw/prediction rows and score totals; F1={report['metrics']['overall']['f1']:.4f}")
    with open(results / "manual_error_analysis.csv", encoding="utf-8-sig", newline="") as file:
        reviewed = list(csv.DictReader(file))
    assert len(reviewed) == 30
    raw, report = saved["main_5000"]
    errors = [i for i, row in enumerate(report["row_statistics"]) if any(v[1] or v[2] for v in row.values()) or parse_prediction(raw[i]["raw_output"]) is None]
    import random
    assert [int(r["row_id"]) for r in reviewed] == random.Random(42).sample(errors, 30)
    for r in reviewed:
        i = int(r["row_id"])
        sample = [{"gold":{"entities":ast.literal_eval(r["gold"])}}]
        individual = score_predictions(sample, [raw[i]["raw_output"]])
        assert individual["row_statistics"][0] == report["row_statistics"][i]
    summary = json.loads((results / "error_summary.json").read_text())
    assert len(errors) == summary["total_erroneous_test_sentences"] == 640
    assert Counter(r["primary_error_category"] for r in reviewed) == summary["category_counts"]
    print("Verified 30 sampled error rows against the saved gold snippets; category counts match.")
    if data_dir is not None:
        data_dir = Path(data_dir)
        hashes = json.loads((results / "dataset_sha256.json").read_text())
        for file, digest in hashes.items():
            assert hashlib.sha256((data_dir/file).read_bytes()).hexdigest() == digest
        train = read_jsonl(data_dir/"train_5000.jsonl")
        ablation = read_jsonl(data_dir/"train_2500.jsonl")
        validation = read_jsonl(data_dir/"validation_500.jsonl")
        assert ablation == train[:2500]
        train_keys = {sentence_key(r["sentence"].split()) for r in train}
        val_keys = {sentence_key(r["sentence"].split()) for r in validation}
        assert len(train_keys)==5000 and len(val_keys)==500 and not train_keys & val_keys
        if gold is not None:
            test_keys = {sentence_key(r["sentence"].split()) for r in gold if r["sentence"].strip()}
            assert not (train_keys | val_keys) & test_keys
        print("Dataset checksums, nested ablation, and available leakage checks passed.")
    print("Full independent gold re-score passed." if gold is not None else
          "Offline integrity checks passed. Full gold re-score requires --full or --archive.")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", action="store_true", help="Download pinned upstream dataset and independently re-score")
    p.add_argument("--archive", help="Local upstream ZIP for independent re-score")
    p.add_argument("--data-dir", help="Optional directory with three processed data JSONL files")
    args = p.parse_args()
    verify(archive=args.archive, full=args.full, data_dir=args.data_dir)

if __name__ == "__main__":
    main()
