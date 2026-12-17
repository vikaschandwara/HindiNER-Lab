"""Re-run the original two-epoch LoRA experiments using saved cleaned data."""
import argparse
import math, gc, json, time
from pathlib import Path
import torch
import transformers
import peft
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed
from peft import LoraConfig, get_peft_model, TaskType
from torch.utils.data import DataLoader
from torch.nn.utils import clip_grad_norm_
from tqdm.auto import tqdm
from .common import (MODEL_ID, MODEL_REVISION, SEED, MAX_SEQUENCE_LENGTH, make_messages, read_jsonl)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="runs/prepared")
    parser.add_argument("--out", default="runs/training")
    parser.add_argument("--experiment", choices=["main","ablation","both"], default="both")
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    OUTPUT_DIR = Path(args.out)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_data = read_jsonl(data_dir / "train_5000.jsonl")
    ablation_data = read_jsonl(data_dir / "train_2500.jsonl")
    validation_data = read_jsonl(data_dir / "validation_500.jsonl")
    ABLATION_SIZE = 2500
    assert len(train_data)==5000 and len(ablation_data)==2500 and len(validation_data)==500
    assert ablation_data == train_data[:ABLATION_SIZE]
    assert torch.cuda.is_available(), "Use a CUDA GPU (original: T4)"
    GPU_NAME = torch.cuda.get_device_name(0)
    GPU_MEMORY_GB = torch.cuda.get_device_properties(0).total_memory / 1024**3
    DTYPE = torch.float16
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    from torch.utils.data import DataLoader

    from torch.nn.utils import clip_grad_norm_

    import gc
    import math

    boundary_adjustments = 0


    def encode_training_sample(sample):

        nonlocal boundary_adjustments

        prompt_text = tokenizer.apply_chat_template(
            make_messages(sample["sentence"]),
            tokenize=False,
            add_generation_prompt=True
        )

        full_text = tokenizer.apply_chat_template(
            make_messages(
                sample["sentence"],
                sample["target"]
            ),
            tokenize=False,
            add_generation_prompt=False
        )

        assert full_text.startswith(prompt_text)

        prompt_ids = tokenizer(
            prompt_text,
            add_special_tokens=False
        )["input_ids"]

        full_ids = tokenizer(
            full_text,
            add_special_tokens=False
        )["input_ids"]

        # Locate the shared token prefix, accounting for
        # possible tokenization differences at the boundary.
        prefix_length = 0

        for a, b in zip(prompt_ids, full_ids):

            if a != b:
                break

            prefix_length += 1

        if prefix_length != len(prompt_ids):
            boundary_adjustments += 1

            assert len(prompt_ids) - prefix_length <= 2

        labels = (
            [-100] * prefix_length
            + full_ids[prefix_length:]
        )

        assert len(full_ids) == len(labels)
        assert len(full_ids) <= MAX_SEQUENCE_LENGTH
        assert any(label != -100 for label in labels)

        return {
            "input_ids": full_ids,
            "labels": labels
        }


    encoded_train = [
        encode_training_sample(sample)
        for sample in tqdm(
            train_data,
            desc="Encoding training"
        )
    ]

    encoded_ablation = encoded_train[:ABLATION_SIZE]

    encoded_validation = [
        encode_training_sample(sample)
        for sample in tqdm(
            validation_data,
            desc="Encoding validation"
        )
    ]

    print("Encoded training rows:", len(encoded_train))
    print("Encoded ablation rows:", len(encoded_ablation))
    print("Encoded validation rows:", len(encoded_validation))
    print("Token boundary adjustments:", boundary_adjustments)

    print(
        "Supervised tokens in first training example:",
        sum(
            label != -100
            for label in encoded_train[0]["labels"]
        )
    )

    MICRO_BATCH_SIZE = 4
    GRAD_ACCUM_STEPS = 4
    EPOCHS = 2
    LEARNING_RATE = 2e-4

    LORA_RANK = 16
    LORA_ALPHA = 32
    LORA_DROPOUT = 0.05

    LORA_TARGETS = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj"
    ]


    def collate_training_batch(samples):

        max_length = max(
            len(sample["input_ids"])
            for sample in samples
        )

        # Pad to a multiple of 8 for efficient GPU operations.
        max_length = math.ceil(max_length / 8) * 8

        input_ids = []
        attention_masks = []
        labels = []

        for sample in samples:

            length = len(sample["input_ids"])
            pad_length = max_length - length

            input_ids.append(
                sample["input_ids"]
                + [tokenizer.pad_token_id] * pad_length
            )

            attention_masks.append(
                [1] * length + [0] * pad_length
            )

            labels.append(
                sample["labels"] + [-100] * pad_length
            )

        return {
            "input_ids": torch.tensor(
                input_ids, dtype=torch.long
            ),
            "attention_mask": torch.tensor(
                attention_masks, dtype=torch.long
            ),
            "labels": torch.tensor(
                labels, dtype=torch.long
            )
        }


    sample_batch = collate_training_batch(
        encoded_train[:MICRO_BATCH_SIZE]
    )

    print("Input shape:", sample_batch["input_ids"].shape)
    print("Label shape:", sample_batch["labels"].shape)

    print(
        "Effective batch size:",
        MICRO_BATCH_SIZE * GRAD_ACCUM_STEPS
    )

    def validation_loss(model, loader):

        model.eval()

        total_loss = 0.0
        total_tokens = 0

        with torch.inference_mode():

            for batch in loader:

                target_tokens = int(
                    (batch["labels"][:, 1:] != -100)
                    .sum().item()
                )

                batch = {
                    key: value.to("cuda:0")
                    for key, value in batch.items()
                }

                with torch.autocast(
                    device_type="cuda",
                    dtype=DTYPE
                ):
                    loss = model(**batch).loss

                total_loss += loss.item() * target_tokens
                total_tokens += target_tokens

        return total_loss / total_tokens

    def train_lora_experiment(
        training_rows,
        experiment_name
    ):

        set_seed(SEED)

        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            revision=MODEL_REVISION,
            torch_dtype=DTYPE,
            low_cpu_mem_usage=True
        ).to("cuda:0")

        base_model.config.use_cache = False

        lora_config = LoraConfig(
            r=LORA_RANK,
            lora_alpha=LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            target_modules=LORA_TARGETS,
            bias="none",
            task_type=TaskType.CAUSAL_LM
        )

        model = get_peft_model(
            base_model,
            lora_config,
            revision=MODEL_REVISION
        )

        model.print_trainable_parameters()

        trainable_params = [
            p for p in model.parameters()
            if p.requires_grad
        ]

        # Keep trainable LoRA parameters in FP32.
        for parameter in trainable_params:
            parameter.data = parameter.data.float()

        trainable_count = sum(
            p.numel() for p in trainable_params
        )

        train_loader = DataLoader(
            training_rows,
            batch_size=MICRO_BATCH_SIZE,
            shuffle=True,
            generator=torch.Generator().manual_seed(SEED),
            collate_fn=collate_training_batch
        )

        val_loader = DataLoader(
            encoded_validation,
            batch_size=MICRO_BATCH_SIZE,
            shuffle=False,
            collate_fn=collate_training_batch
        )

        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=LEARNING_RATE,
            weight_decay=0.01
        )

        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=(DTYPE == torch.float16)
        )

        output_path = OUTPUT_DIR / experiment_name
        output_path.mkdir(exist_ok=True)

        history = []

        best_val_loss = float("inf")
        best_epoch = None
        optimizer_steps = 0
        skipped_optimizer_steps = 0

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

        start_time = time.perf_counter()

        with open(
            output_path / "step_logs.jsonl",
            "w",
            encoding="utf-8"
        ) as log_file:

            for epoch in range(EPOCHS):

                model.train()
                optimizer.zero_grad(set_to_none=True)

                epoch_loss = 0.0
                epoch_tokens = 0

                progress = tqdm(
                    enumerate(train_loader),
                    total=len(train_loader),
                    desc=f"{experiment_name} epoch {epoch+1}"
                )

                for step, batch in progress:

                    target_tokens = int(
                        (batch["labels"][:, 1:] != -100)
                        .sum().item()
                    )

                    batch = {
                        key: value.to("cuda:0")
                        for key, value in batch.items()
                    }

                    group_start = (
                        step // GRAD_ACCUM_STEPS
                    ) * GRAD_ACCUM_STEPS

                    group_size = min(
                        GRAD_ACCUM_STEPS,
                        len(train_loader) - group_start
                    )

                    with torch.autocast(
                        device_type="cuda",
                        dtype=DTYPE
                    ):

                        loss = model(**batch).loss

                        scaled_loss = loss / group_size

                    if not torch.isfinite(loss).item():
                        raise RuntimeError(
                            "Non-finite training loss detected"
                        )

                    scaler.scale(scaled_loss).backward()

                    epoch_loss += loss.item() * target_tokens
                    epoch_tokens += target_tokens

                    should_update = (
                        (step + 1) % GRAD_ACCUM_STEPS == 0
                        or step + 1 == len(train_loader)
                    )

                    if should_update:

                        scaler.unscale_(optimizer)

                        clip_grad_norm_(
                            trainable_params,
                            max_norm=1.0
                        )

                        old_scale = scaler.get_scale()

                        scaler.step(optimizer)
                        scaler.update()

                        if scaler.get_scale() < old_scale:
                            skipped_optimizer_steps += 1

                        optimizer.zero_grad(set_to_none=True)

                        optimizer_steps += 1

                        if optimizer_steps % 25 == 0:

                            log_file.write(
                                json.dumps({
                                    "epoch": epoch + 1,
                                    "optimizer_step": optimizer_steps,
                                    "running_training_loss": (
                                        epoch_loss / epoch_tokens
                                    )
                                }) + "\n"
                            )

                            log_file.flush()

                    progress.set_postfix(
                        loss=f"{epoch_loss / epoch_tokens:.4f}"
                    )

                # Epoch completed: validation-only selection
                train_loss = epoch_loss / epoch_tokens

                val_loss = validation_loss(
                    model,
                    val_loader
                )

                if not math.isfinite(val_loss):
                    raise RuntimeError(
                        "Non-finite validation loss detected"
                    )

                record = {
                    "epoch": epoch + 1,
                    "train_loss": train_loss,
                    "validation_loss": val_loss
                }

                history.append(record)

                print(
                    f"\nEpoch {epoch+1}: "
                    f"train_loss={train_loss:.4f}, "
                    f"validation_loss={val_loss:.4f}"
                )

                if val_loss < best_val_loss:

                    best_val_loss = val_loss
                    best_epoch = epoch + 1

                    model.save_pretrained(
                        output_path / "best_adapter"
                    )

                    tokenizer.save_pretrained(
                        output_path / "best_adapter"
                    )

                    print("Saved new best validation checkpoint.")

                with open(
                    output_path / "history.json",
                    "w"
                ) as file:
                    json.dump(history, file, indent=2)

        torch.cuda.synchronize()

        training_time = (
            time.perf_counter() - start_time
        )

        report = {
            "experiment": experiment_name,
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "training_examples": len(training_rows),
            "validation_examples": len(encoded_validation),
            "trainable_parameters": trainable_count,
            "gpu": GPU_NAME,
            "gpu_memory_gb": GPU_MEMORY_GB,
            "precision": str(DTYPE),
            "peak_gpu_memory_gb": (
                torch.cuda.max_memory_allocated()
                / 1024**3
            ),
            "training_time_seconds": training_time,
            "epochs": EPOCHS,
            "seed": SEED,
            "learning_rate": LEARNING_RATE,
            "micro_batch_size": MICRO_BATCH_SIZE,
            "gradient_accumulation": GRAD_ACCUM_STEPS,
            "lora_rank": LORA_RANK,
            "lora_alpha": LORA_ALPHA,
            "lora_dropout": LORA_DROPOUT,
            "lora_target_modules": LORA_TARGETS,
            "optimizer": "AdamW",
            "weight_decay": 0.01,
            "gradient_clipping": 1.0,
            "optimizer_step_attempts": optimizer_steps,
            "skipped_optimizer_steps": skipped_optimizer_steps,
            "best_epoch": best_epoch,
            "best_validation_loss": best_val_loss,
            "history": history,
            "transformers_version": transformers.__version__,
            "peft_version": peft.__version__,
            "torch_version": torch.__version__
        }

        with open(
            output_path / "training_report.json",
            "w"
        ) as file:

            json.dump(report, file, indent=2)

        print(f"\n{experiment_name} completed successfully.")
        print("Best epoch:", best_epoch)
        print("Best validation loss:", best_val_loss)

        print(
            f"Total GPU training-phase time: "
            f"{training_time / 60:.2f} minutes"
        )

        print(
            f"Peak GPU memory: "
            f"{report['peak_gpu_memory_gb']:.2f} GB"
        )

        del optimizer, scaler, trainable_params
        del model, base_model

        gc.collect()
        torch.cuda.empty_cache()

        return report

    if args.experiment in ("main","both"):
        train_lora_experiment(encoded_train, "main_5000")
    if args.experiment in ("ablation","both"):
        train_lora_experiment(encoded_ablation, "ablation_2500")

if __name__ == "__main__":
    main()
