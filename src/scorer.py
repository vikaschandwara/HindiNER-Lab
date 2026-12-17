"""Strict original entity-level multiset scorer."""
import json
import unicodedata
from collections import Counter
from .common import ENTITY_TYPES

def reject_duplicate_keys(pairs):

    result = {}

    for key, value in pairs:

        if key in result:
            raise ValueError("Duplicate JSON key")

        result[key] = value

    return result


def parse_prediction(raw_text):

    try:
        obj = json.loads(
            raw_text.strip(),
            object_pairs_hook=reject_duplicate_keys
        )

        if not isinstance(obj, dict):
            return None

        if set(obj.keys()) != {"entities"}:
            return None

        if not isinstance(obj["entities"], list):
            return None

        for entity in obj["entities"]:

            if not isinstance(entity, dict):
                return None

            if set(entity.keys()) != {"text", "type"}:
                return None

            if (
                not isinstance(entity["text"], str)
                or not entity["text"].strip()
            ):
                return None

            if (
                not isinstance(entity["type"], str)
                or entity["type"] not in ENTITY_TYPES
            ):
                return None

        return obj

    except (ValueError, TypeError):
        return None


def normalize_entity(text):

    text = unicodedata.normalize("NFC", text)

    return " ".join(text.split())


def entity_counter(obj, entity_type):

    return Counter(
        normalize_entity(entity["text"])

        for entity in obj["entities"]

        if entity["type"] == entity_type
    )


def calculate_metrics(tp, fp, fn):

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


def score_predictions(dataset, raw_predictions):

    assert len(dataset) == len(raw_predictions)

    totals = {
        entity_type: [0, 0, 0]
        for entity_type in ["PER", "ORG", "LOC"]
    }

    invalid_count = 0
    row_statistics = []

    for row, raw in zip(dataset, raw_predictions):

        prediction = parse_prediction(raw)

        if prediction is None:
            invalid_count += 1
            prediction = {"entities": []}

        row_counts = {}

        for entity_type in ["PER", "ORG", "LOC"]:

            gold = entity_counter(
                row["gold"], entity_type
            )

            pred = entity_counter(
                prediction, entity_type
            )

            tp = sum((gold & pred).values())
            fp = sum((pred - gold).values())
            fn = sum((gold - pred).values())

            totals[entity_type][0] += tp
            totals[entity_type][1] += fp
            totals[entity_type][2] += fn

            row_counts[entity_type] = [tp, fp, fn]

        row_statistics.append(row_counts)

    metrics = {
        entity_type: calculate_metrics(*counts)
        for entity_type, counts in totals.items()
    }

    overall = [
        sum(counts[i] for counts in totals.values())
        for i in range(3)
    ]

    metrics["overall"] = calculate_metrics(*overall)

    return {
        "metrics": metrics,
        "total_predictions": len(raw_predictions),
        "invalid_json_count": invalid_count,
        "invalid_json_rate": (
            invalid_count / len(raw_predictions)
        ),
        "row_statistics": row_statistics
    }

