"""Recreate the seeded 30-error review selection from the original scored raw outputs."""
import argparse
import json
import random
from collections import Counter
from pathlib import Path
from .common import download_archive, load_test, read_jsonl, write_jsonl
from .scorer import parse_prediction, normalize_entity

def all_entity_counter(obj):
    return Counter((normalize_entity(e["text"]), e["type"]) for e in obj["entities"])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", help="Local upstream dataset ZIP")
    p.add_argument("--raw", default="results/main_5000_raw.jsonl")
    p.add_argument("--out", default="runs/error_review_sample.jsonl")
    args=p.parse_args()
    test,_=load_test(args.archive or download_archive())
    raw=read_jsonl(args.raw)
    assert len(test)==len(raw)==867
    errors=[]
    for row, record in zip(test,raw):
        assert row["row_id"]==record["row_id"]
        parsed=parse_prediction(record["raw_output"])
        valid=parsed is not None
        pred=parsed if valid else {"entities":[]}
        gold_counts=all_entity_counter(row["gold"])
        pred_counts=all_entity_counter(pred)
        missing=list((gold_counts-pred_counts).elements())
        extra=list((pred_counts-gold_counts).elements())
        if missing or extra or not valid:
            errors.append(dict(row_id=row["row_id"],sentence=row["sentence"],
                gold=row["gold"]["entities"], prediction=pred["entities"],
                missing_entities=missing, extra_entities=extra, valid_format=valid))
    sample=random.Random(42).sample(errors,30)
    out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
    write_jsonl(out,sample)
    print(f"Selected 30 of {len(errors)} erroneous sentences. See {out}.")
    print("Human classifications are preserved separately in results/manual_error_analysis.csv.")

if __name__=="__main__":
    main()
