"""Reproduce inference from the published adapter or the original base model."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
from .common import (
    MODEL_ID, MODEL_REVISION, MODEL_REPO, BATCH_SIZE, MAX_NEW_TOKENS,
    download_archive, load_test, write_json, write_jsonl
)
from .scorer import parse_prediction, score_predictions

ROOT = Path(__file__).resolve().parents[1]

def download_adapter(repo, subfolder="", revision=None):
    from huggingface_hub import hf_hub_download, HfApi
    # Resolve one snapshot, and check its two essential files against the
    # SHA-256 of the actual adapters used in the recorded experiment.
    revision = revision or HfApi().model_info(repo).sha
    checksums = json.loads((ROOT / "results/adapter_sha256.json").read_text())
    for name in ["adapter_config.json", "adapter_model.safetensors"]:
        key = (subfolder + "/" if subfolder else "") + name
        path = Path(hf_hub_download(repo_id=repo, filename=key, revision=revision))
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != checksums[key]:
            raise ValueError(f"Adapter checksum mismatch: {key}. Use the original published revision.")
    return path.parent, revision

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=["main","ablation","baseline","all"], default="main")
    parser.add_argument("--archive", help="Original Naamapadam ZIP, if already downloaded")
    parser.add_argument("--adapter-repo", default=MODEL_REPO)
    parser.add_argument("--adapter-revision", help="Optional explicit Hub model repo commit")
    parser.add_argument("--local-adapter", type=Path, help="Local best_adapter directory, for one non-baseline run")
    parser.add_argument("--out", default="runs/reproduced")
    args = parser.parse_args()
    if args.local_adapter and args.experiment not in ("main","ablation"):
        parser.error("--local-adapter requires --experiment main or ablation")
    import torch
    import numpy as np
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    from .inference import run_inference
    assert torch.cuda.is_available(), "Exact experiment uses CUDA FP16 (Tesla T4)."
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dataset, test_stats = load_test(args.archive or download_archive())
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokens = [len(x) for x in tokenizer([r["sentence"] for r in dataset], add_special_tokens=False)["input_ids"]]
    tokenizer_stats = dict(
        mean_tokens_per_sentence=float(np.mean(tokens)),
        median_tokens_per_sentence=float(np.median(tokens)),
        p95_tokens_per_sentence=float(np.percentile(tokens, 95)),
        max_tokens_per_sentence=int(max(tokens)),
        tokens_per_word=sum(tokens) / sum(len(r["sentence"].split()) for r in dataset)
    )
    runs = ["baseline", "main", "ablation"] if args.experiment == "all" else [args.experiment]
    for kind in runs:
        name = {"main":"main_5000","ablation":"ablation_2500","baseline":"baseline"}[kind]
        base = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REVISION,
            torch_dtype=torch.float16, low_cpu_mem_usage=True).to("cuda:0")
        adapter_revision = None
        model = base
        if kind != "baseline":
            if args.local_adapter:
                adapter = args.local_adapter
            else:
                adapter, adapter_revision = download_adapter(args.adapter_repo,
                    "ablation_2500" if kind == "ablation" else "", args.adapter_revision)
            model = PeftModel.from_pretrained(base, adapter, is_trainable=False)
        model.config.use_cache = True
        predictions, duration = run_inference(model, dataset, name, tokenizer, out)
        report = score_predictions(dataset, predictions)
        report.update(model_id=MODEL_ID, model_revision=MODEL_REVISION,
            adapter_revision=adapter_revision, experiment=name, gpu=torch.cuda.get_device_name(0),
            precision="torch.float16", batch_size=BATCH_SIZE, max_new_tokens=MAX_NEW_TOKENS,
            tokenizer_statistics=tokenizer_stats, test_structure_statistics=test_stats,
            inference_time_seconds=duration)
        write_json(out / f"{name}_results.json", report)
        filename = {"main":"predictions.jsonl","ablation":"ablation_predictions.jsonl",
                    "baseline":"baseline_predictions.jsonl"}[kind]
        write_jsonl(out / filename, [parse_prediction(p) or {"entities": []} for p in predictions])
        for entity, m in report["metrics"].items():
            print(f"{entity}: P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f}")
        print(f"Invalid JSON: {report['invalid_json_rate']:.2%}")
        del model, base
        gc.collect()
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
