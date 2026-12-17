"""Batched deterministic generation, as in the original run."""
import json, time
import torch
from tqdm.auto import tqdm
from .common import BATCH_SIZE, MAX_NEW_TOKENS, make_messages

def run_inference(model, dataset, experiment_name, tokenizer, OUTPUT_DIR):

    model.eval()
    tokenizer.padding_side = "left"

    device = next(model.parameters()).device

    raw_predictions = []

    raw_file = OUTPUT_DIR / (
        f"{experiment_name}_raw.jsonl"
    )

    torch.cuda.synchronize()
    start_time = time.perf_counter()

    with open(
        raw_file, "w", encoding="utf-8"
    ) as file:

        for start in tqdm(
            range(0, len(dataset), BATCH_SIZE),
            desc=f"Evaluating {experiment_name}"
        ):

            batch = dataset[start:start + BATCH_SIZE]

            prompts = [
                tokenizer.apply_chat_template(
                    make_messages(row["sentence"]),
                    tokenize=False,
                    add_generation_prompt=True
                )
                for row in batch
            ]

            inputs = tokenizer(
                prompts,
                padding=True,
                add_special_tokens=False,
                return_tensors="pt"
            ).to(device)

            with torch.inference_mode():

                generated = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tokenizer.pad_token_id
                )

            continuation = generated[
                :, inputs["input_ids"].shape[1]:
            ]

            outputs = tokenizer.batch_decode(
                continuation,
                skip_special_tokens=True
            )

            for row, output in zip(batch, outputs):

                raw_predictions.append(output)

                file.write(
                    json.dumps({
                        "row_id": row["row_id"],
                        "raw_output": output
                    }, ensure_ascii=False) + "\n"
                )

            file.flush()

    torch.cuda.synchronize()

    duration = time.perf_counter() - start_time

    assert len(raw_predictions) == len(dataset)

    print(f"\n{experiment_name} inference completed.")
    print("Predictions:", len(raw_predictions))
    print(f"Total inference time: {duration:.2f}s")
    print(
        f"Average time per sentence: "
        f"{duration / len(dataset):.3f}s"
    )

    return raw_predictions, duration
