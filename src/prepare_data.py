"""Audit, clean, reservoir-sample and export the original dataset (CPU)."""
import argparse
from pathlib import Path
from collections import Counter, defaultdict
import json, hashlib, time, random
from itertools import combinations
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from transformers import AutoTokenizer
from .common import (DATASET_ID, DATASET_REVISION, MODEL_ID, MODEL_REVISION,
    SEED, VALID_TAGS, ENTITY_TYPES, EXPECTED_COUNTS, download_archive,
    iter_rows as source_rows, normalize_sentence, sentence_key, valid_bio_sequence,
    bio_to_json, SYSTEM_PROMPT, make_messages)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", help="Local upstream ZIP (otherwise download pinned revision)")
    parser.add_argument("--out", default="runs/prepared")
    args = parser.parse_args()
    archive_path = args.archive or download_archive()
    revision = DATASET_REVISION
    expected_counts = EXPECTED_COUNTS
    OUTPUT_DIR = Path(args.out)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    def iter_rows(split):
        return source_rows(archive_path, split)

    import time

    from tqdm.auto import tqdm

    audit_start = time.perf_counter()

    split_keys = {}
    audit_stats = {}
    tag_distributions = {}
    noise_examples = defaultdict(list)

    first_train_labels = {}
    train_conflict_keys = set()

    for split in ["test", "validation", "train"]:

        print(f"\nAuditing {split}...")

        keys = Counter()
        stats = Counter()
        tag_counts = Counter()

        for row_id, row in enumerate(
            tqdm(
                iter_rows(split),
                total=expected_counts[split],
                desc=split
            )
        ):

            stats["total_rows"] += 1

            words = row.get("words")
            tags = row.get("ner")

            # Check sentence structure
            if (
                not isinstance(words, list)
                or not words
                or not all(isinstance(w, str) for w in words)
                or not normalize_sentence(words)
            ):
                stats["invalid_sentence"] += 1
                continue

            # Record sentence even when annotation is invalid,
            # so it still participates in leakage detection.
            key = sentence_key(words)
            keys[key] += 1

            # Do not use test annotations during data preparation.
            if split == "test":
                continue

            # Check token/tag alignment
            if (
                not isinstance(tags, list)
                or len(words) != len(tags)
                or not all(isinstance(t, str) for t in tags)
            ):
                stats["malformed_annotations"] += 1
                continue

            # Check allowed label types
            if any(tag not in VALID_TAGS for tag in tags):
                stats["unknown_tags"] += 1
                continue

            tag_counts.update(tags)

            # Detect conflicting annotations for repeated
            # normalized training sentences.
            if split == "train":

                label_hash = hashlib.sha256(
                    " ".join(tags).encode("utf-8")
                ).digest()

                if key in first_train_labels:

                    if first_train_labels[key] != label_hash:
                        train_conflict_keys.add(key)

                else:
                    first_train_labels[key] = label_hash

            # Check BIO consistency
            if not valid_bio_sequence(tags):

                stats["invalid_bio"] += 1

                if (
                    split == "train"
                    and len(noise_examples["invalid_bio"]) < 5
                ):
                    noise_examples["invalid_bio"].append({
                        "row_id": row_id,
                        "sentence": " ".join(words),
                        "tags": tags
                    })

                continue

            stats["valid_bio_rows"] += 1
            stats["total_word_tokens"] += len(words)

            if all(tag == "O" for tag in tags):
                stats["no_entity_rows"] += 1
            else:
                stats["entity_rows"] += 1

        # Within-split duplication statistics
        stats["unique_sentences"] = len(keys)

        stats["duplicate_extra_rows"] = sum(
            count - 1
            for count in keys.values()
            if count > 1
        )

        stats["duplicate_groups"] = sum(
            count > 1
            for count in keys.values()
        )

        split_keys[split] = keys
        audit_stats[split] = dict(stats)
        tag_distributions[split] = dict(tag_counts)

    audit_duration = time.perf_counter() - audit_start

    print("\nDataset audit completed.")
    print(f"Execution time: {audit_duration:.2f} seconds")

    import pandas as pd

    audit_df = pd.DataFrame(audit_stats).T

    print(audit_df.fillna("—"))

    print(
        "\nTraining sentence groups with inconsistent tags:",
        len(train_conflict_keys)
    )

    from itertools import combinations

    overlap_results = []

    for a, b in combinations(
        ["train", "validation", "test"], 2
    ):

        shared_keys = (
            split_keys[a].keys() &
            split_keys[b].keys()
        )

        result = {
            "split_a": a,
            "split_b": b,
            "shared_unique_sentences": len(shared_keys),
            "affected_rows_a": sum(
                split_keys[a][key] for key in shared_keys
            ),
            "affected_rows_b": sum(
                split_keys[b][key] for key in shared_keys
            )
        }

        overlap_results.append(result)

    overlap_df = pd.DataFrame(overlap_results)

    print(overlap_df)

    print("\nCross-split leakage audit completed.")

    tag_df = pd.DataFrame(tag_distributions).T

    tag_df = tag_df.loc[
        ["train", "validation"]
    ].fillna(0).astype(int)

    print(tag_df)

    for split in ["train", "validation"]:

        counts = tag_distributions[split]

        print(f"\n{split.upper()}")

        for entity in ["PER", "ORG", "LOC"]:

            count = counts.get(f"B-{entity}", 0)

            print(f"{entity}: {count:,} beginning tags")

    audit_report = {
        "dataset_id": DATASET_ID,
        "dataset_revision": revision,
        "random_seed": SEED,
        "normalization": "Unicode NFC + whitespace removal",
        "audit_statistics": audit_stats,
        "cross_split_overlaps": overlap_results,
        "tag_distributions": tag_distributions,
        "training_conflicting_tag_groups": len(
            train_conflict_keys
        ),
        "noise_examples": dict(noise_examples),
        "audit_duration_seconds": audit_duration
    }

    with open(
        OUTPUT_DIR / "dataset_audit.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            audit_report,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("Dataset audit saved successfully.")
    print(
        (OUTPUT_DIR / "dataset_audit.json").resolve()
    )

    import random

    TRAIN_CANDIDATES = 6500
    VAL_CANDIDATES = 1500

    cleaning_stats = {}


    def clean_and_sample(split, capacity):

        rng = random.Random(SEED)
        stats = Counter()
        seen = set()
        reservoir = []

        for row_id, row in enumerate(
            tqdm(
                iter_rows(split),
                total=expected_counts[split],
                desc=f"Cleaning {split}"
            )
        ):

            stats["input_rows"] += 1

            words = row.get("words")
            tags = row.get("ner")

            # Rule 1: Empty or malformed sentence
            if (
                not isinstance(words, list)
                or not words
                or not all(isinstance(w, str) for w in words)
                or not normalize_sentence(words)
            ):
                stats["removed_invalid_sentence"] += 1
                continue

            key = sentence_key(words)

            # Rule 2: Prevent test leakage
            if key in split_keys["test"]:
                stats["removed_test_overlap"] += 1
                continue

            # Rule 3: Prevent train-validation leakage
            if (
                split == "train"
                and key in split_keys["validation"]
            ):
                stats["removed_validation_overlap"] += 1
                continue

            # Rule 4: Malformed annotation
            if (
                not isinstance(tags, list)
                or len(words) != len(tags)
                or not all(isinstance(t, str) for t in tags)
            ):
                stats["removed_malformed_annotation"] += 1
                continue

            # Rule 5: Invalid BIO sequence
            if not valid_bio_sequence(tags):
                stats["removed_invalid_bio"] += 1
                continue

            # Rule 6: Conflicting training annotations
            if (
                split == "train"
                and key in train_conflict_keys
            ):
                stats["removed_conflicting_annotation"] += 1
                continue

            # Exclude repeated validation groups conservatively.
            if (
                split == "validation"
                and split_keys["validation"][key] > 1
            ):
                stats["removed_duplicate_validation_group"] += 1
                continue

            # Convert BIO annotations to entity JSON
            target = bio_to_json(words, tags)

            # Rule 7: Reject punctuation-only entities
            if any(
                not any(c.isalnum() for c in entity["text"])
                for entity in target["entities"]
            ):
                stats["removed_punctuation_only_entity"] += 1
                continue

            # Rule 8: Deduplicate sentences
            if key in seen:
                stats["removed_duplicate"] += 1
                continue

            seen.add(key)

            # Eligible training or validation row
            sentence = " ".join(words)

            sample = {
                "source_row_id": row_id,
                "sentence": sentence,
                "target": json.dumps(
                    target,
                    ensure_ascii=False,
                    separators=(",", ":")
                )
            }

            stats["eligible_rows"] += 1

            # Uniform reservoir sampling
            n = stats["eligible_rows"]

            if len(reservoir) < capacity:
                reservoir.append(sample)
            else:
                j = rng.randrange(n)

                if j < capacity:
                    reservoir[j] = sample

        stats["sampled_rows"] = len(reservoir)

        # Ensure every input row has been accounted for
        removed = sum(
            count for rule, count in stats.items()
            if rule.startswith("removed_")
        )

        assert (
            removed + stats["eligible_rows"]
            == stats["input_rows"]
        )

        cleaning_stats[split] = dict(stats)

        return reservoir


    train_candidates = clean_and_sample(
        "train",
        TRAIN_CANDIDATES
    )

    val_candidates = clean_and_sample(
        "validation",
        VAL_CANDIDATES
    )

    print("\nTraining candidates:", len(train_candidates))
    print("Validation candidates:", len(val_candidates))

    print(
        pd.DataFrame(cleaning_stats).fillna(0).astype(int)
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)

    import numpy as np

    MAX_SEQUENCE_LENGTH = 512

    TRAIN_SIZE = 5000
    ABLATION_SIZE = 2500
    VALIDATION_SIZE = 500


    def filter_by_token_length(samples):

        accepted = []
        lengths = []

        for start in tqdm(
            range(0, len(samples), 128),
            desc="Checking token lengths"
        ):

            batch = samples[start:start + 128]

            texts = [
                tokenizer.apply_chat_template(
                    make_messages(
                        sample["sentence"],
                        sample["target"]
                    ),
                    tokenize=False,
                    add_generation_prompt=False
                )
                for sample in batch
            ]

            encoded = tokenizer(
                texts,
                add_special_tokens=False,
                truncation=False
            )

            for sample, ids in zip(
                batch, encoded["input_ids"]
            ):

                length = len(ids)
                lengths.append(length)

                if length <= MAX_SEQUENCE_LENGTH:
                    accepted.append(sample)

        summary = {
            "input_candidates": len(samples),
            "accepted": len(accepted),
            "removed_overlength": (
                len(samples) - len(accepted)
            ),
            "mean_tokens": float(np.mean(lengths)),
            "p95_tokens": float(np.percentile(lengths, 95)),
            "max_tokens": int(max(lengths))
        }

        return accepted, summary


    train_valid, train_length_stats = filter_by_token_length(
        train_candidates
    )

    val_valid, val_length_stats = filter_by_token_length(
        val_candidates
    )

    random.Random(SEED).shuffle(train_valid)
    random.Random(SEED + 1).shuffle(val_valid)

    assert len(train_valid) >= TRAIN_SIZE
    assert len(val_valid) >= VALIDATION_SIZE

    train_data = train_valid[:TRAIN_SIZE]

    # A nested subset for a controlled dataset-size ablation.
    ablation_data = train_data[:ABLATION_SIZE]

    validation_data = val_valid[:VALIDATION_SIZE]

    print("\nTraining length statistics:")
    print(train_length_stats)

    print("\nValidation length statistics:")
    print(val_length_stats)

    print("\nFINAL DATASET SIZES")
    print("Main training:", len(train_data))
    print("Ablation training:", len(ablation_data))
    print("Validation:", len(validation_data))

    def get_sample_keys(samples):

        return {
            sentence_key(sample["sentence"].split())
            for sample in samples
        }


    train_final_keys = get_sample_keys(train_data)
    ablation_final_keys = get_sample_keys(ablation_data)
    val_final_keys = get_sample_keys(validation_data)
    test_final_keys = split_keys["test"].keys()

    assert len(train_final_keys) == len(train_data)

    assert len(val_final_keys) == len(validation_data)

    assert len(ablation_final_keys) == len(ablation_data)

    assert not (
        train_final_keys & test_final_keys
    )

    assert not (
        val_final_keys & test_final_keys
    )

    assert not (
        train_final_keys & val_final_keys
    )

    assert ablation_final_keys <= train_final_keys

    print("Training duplicates: 0")
    print("Validation duplicates: 0")
    print("Ablation duplicates: 0")
    print("Train-test overlap: 0")
    print("Validation-test overlap: 0")
    print("Train-validation overlap: 0")
    print("Ablation subset verification: PASSED")

    print("\nALL LEAKAGE CHECKS PASSED.")

    def save_jsonl(samples, filename):

        path = OUTPUT_DIR / filename

        with open(path, "w", encoding="utf-8") as file:

            for sample in samples:
                file.write(
                    json.dumps(
                        sample,
                        ensure_ascii=False
                    ) + "\n"
                )

        print(f"Saved {len(samples)} rows: {path}")


    save_jsonl(train_data, "train_5000.jsonl")
    save_jsonl(ablation_data, "train_2500.jsonl")
    save_jsonl(validation_data, "validation_500.jsonl")


    def summarize_samples(samples):

        counts = Counter()

        for sample in samples:

            entities = json.loads(
                sample["target"]
            )["entities"]

            counts["sentences"] += 1

            if not entities:
                counts["no_entity_sentences"] += 1

            for entity in entities:
                counts[entity["type"]] += 1

        return dict(counts)


    preparation_report = {
        "dataset_revision": revision,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "seed": SEED,
        "max_sequence_length": MAX_SEQUENCE_LENGTH,
        "system_prompt": SYSTEM_PROMPT,
        "cleaning_statistics": cleaning_stats,
        "training_length_statistics": train_length_stats,
        "validation_length_statistics": val_length_stats,
        "main_training": summarize_samples(train_data),
        "ablation_training": summarize_samples(ablation_data),
        "validation": summarize_samples(validation_data),
        "final_leakage_checks": "passed"
    }

    with open(
        OUTPUT_DIR / "data_preparation.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            preparation_report,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\nFINAL ENTITY DISTRIBUTION")

    print(pd.DataFrame({
        "train_5000": summarize_samples(train_data),
        "ablation_2500": summarize_samples(ablation_data),
        "validation_500": summarize_samples(validation_data)
    }).T)

    print("\nDataset preparation completed.")

if __name__ == "__main__":
    main()
