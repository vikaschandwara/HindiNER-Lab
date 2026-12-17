# HindiNER-Lab

Data-centric Hindi named entity recognition with a small instruction model, LoRA and reproducible evaluation.

**Vikas Chandwara · B.Tech Electrical Engineering, MNIT Jaipur**  
AI Research Intern (Models, Data & Evals) assessment · December 2026

[Model and adapters on Hugging Face](https://huggingface.co/vikaschandwara/HindiNER-Qwen2.5-0.5B) · [Processed dataset on Hugging Face](https://huggingface.co/datasets/vikaschandwara/naamapadam-hi-processed) · [Resume](https://drive.google.com/file/d/1FWsOEwvn6vMBxH-9ujk7Z61vT5gG7Lov/view?usp=sharing)

## 1. Summary

I fine-tuned Qwen2.5-0.5B-Instruct to extract person (PER), organisation (ORG) and location (LOC) entities from Hindi sentences as JSON. The dataset was audited before sampling because its machine-projected labels contain noise and its nominal splits overlap. The main model used 5,000 cleaned examples and a nested 2,500-example dataset served as the ablation. Both runs used only a single free Kaggle Tesla T4 GPU and selected checkpoints by the same leakage-free validation loss.

The zero-shot baseline scored **9.76% micro F1**; the main LoRA adapter reached **56.06%** (+46.30 percentage points, paired 95% CI +43.26 to +49.30). The main model returned schema-valid JSON on all 867 test rows, compared with 87.43% for the baseline. The gain is substantial, although the model still misses many entities and is not production-ready.

![Entity-level F1 comparison](figures/f1_comparison.png)

## 2. Results

All scores below use the identical 867-row test set, original order, prompt, decoding and scorer. Values are percentages, except counts and seconds. Overall is micro-averaged across entity types, not an arithmetic mean of the three F1 values.

| Model | Entity | Precision | Recall | F1 | F1 95% bootstrap CI |
|---|---|---:|---:|---:|---:|
| Baseline | PER | 10.41 | 8.99 | 9.65 | 6.77–13.00 |
| Baseline | ORG | 9.99 | 14.10 | 11.69 | 9.16–14.38 |
| Baseline | LOC | 11.15 | 5.37 | 7.25 | 4.60–10.23 |
| Baseline | OVERALL | 10.35 | 9.23 | 9.76 | 8.17–11.44 |
| LoRA-2500 | PER | 49.94 | 51.01 | 50.47 | 45.78–55.15 |
| LoRA-2500 | ORG | 32.93 | 36.38 | 34.57 | 30.30–38.87 |
| LoRA-2500 | LOC | 52.30 | 44.46 | 48.06 | 43.33–52.77 |
| LoRA-2500 | OVERALL | 45.42 | 44.95 | 45.18 | 42.47–48.05 |
| LoRA-5000 | PER | 64.71 | 58.73 | 61.58 | 56.94–66.00 |
| LoRA-5000 | ORG | 46.41 | 41.90 | 44.04 | 39.50–48.42 |
| LoRA-5000 | LOC | 68.66 | 52.44 | 59.46 | 54.44–64.11 |
| LoRA-5000 | OVERALL | 60.60 | 52.15 | 56.06 | 53.19–58.90 |

| Model | TP | FP | FN | Invalid JSON | Inference time (s) | Sec/row |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 178 | 1541 | 1751 | 109/867 (12.57%) | 461.94 | 0.533 |
| LoRA-2500 | 867 | 1042 | 1062 | 0/867 (0.00%) | 429.95 | 0.496 |
| LoRA-5000 | 1006 | 654 | 923 | 0/867 (0.00%) | 385.62 | 0.445 |

The model's improved accuracy is not solely a formatting effect: precision and recall both increased substantially. Organisation extraction remains the weakest category (44.04% F1). Exactly 640 of 867 sentences contained at least one model error; entity F1 should not be confused with sentence-level accuracy.

### Statistical uncertainty and ablation

The reported percentile confidence intervals were computed from 5,000 bootstrap resamples of sentence rows with replacement (seed 42). Each resample uses identical row indices for every model; F1 is recomputed from summed TP/FP/FN, rather than averaging per-sentence F1. This estimates test-sampling uncertainty, not variability across training seeds. The test set has one duplicated nonempty sentence group; treating rows as independent may imperfectly capture that dependence.

| Paired comparison | Observed gain (pp) | 95% CI (pp) |
|---|---:|---:|
| LoRA-5000 vs baseline | +46.30 | +43.26 to +49.30 |
| LoRA-5000 vs LoRA-2500 | +10.88 | +8.69 to +12.99 |

Both intervals exclude zero. This supports a positive improvement under this protocol. The ablation compares a nested half-size training set at fixed epoch budget, seed, learning rate, model, prompt, preprocessing, validation set and checkpoint-selection policy. Dataset size is the intended changed factor; because it also changes the number of optimizer updates, these results do **not** isolate diversity from training compute or quantify the causal impact of cleaning. No hyperparameter or checkpoint was chosen on test results.

## 3. Data provenance and audit

Source: [AI4Bharat Naamapadam](https://huggingface.co/datasets/ai4bharat/naamapadam), Hindi (hi), pinned revision `9d4f21ac57d11ed4f9ea64854fdc9f5618e61acc`. The original Hindi ZIP was read directly as JSON lines rather than using the legacy loader. Training and validation labels are projected from automatically annotated English parallel text; test labels were manually annotated. The dataset card declares CC0 for its packaging, while the [legacy loading script](https://huggingface.co/datasets/ai4bharat/naamapadam/blob/9d4f21ac57d11ed4f9ea64854fdc9f5618e61acc/naamapadam.py) declares CC BY-NC: I preserve that discrepancy rather than relicense the derived data.

| Split | Assessment rows | Actual rows | Unique nonempty normalized sentences | Duplicate extra nonempty rows | Invalid BIO (train/val) |
|---|---:|---:|---:|---:|---:|
| Train | 985,787 | 985,787 | 961,751 | 24,036 | 3,825 |
| Validation | 13,460 | 13,460 | 13,455 | 5 | 56 |
| Test | 867 | 867 | 863 | 1 | Not used for cleaning |

The upstream card lists 437 Hindi test rows; the archive actually contains 867, matching the assessment. The raw archive stores `words` and `ner` with string BIO labels, whereas the legacy loader exposes `tokens` and `ner_tags` as token/tag fields with numeric class IDs. Reading strings avoids ambiguities in the numeric examples and loader mapping. Three test sentences have empty text; they remain in the final evaluation.

### Cross-split overlaps

Normalization for leakage: join source tokens with spaces, apply Unicode NFC, remove all whitespace, and hash using SHA-256. Case, punctuation and spelling are preserved. This conservative method catches whitespace/token-spacing variants, but not paraphrases; it can also equate genuinely different strings differing only by whitespace.

| Split pair | Shared unique sentence keys | Affected rows, first split | Affected rows, second split |
|---|---:|---:|---:|
| Train–validation | 602 | 743 | 602 |
| Train–test | 17 | 21 | 17 |
| Validation–test | 357 | 357 | 357 |

The validation-test overlap is particularly concerning: 357 of the 867 test rows have a shared normalized sentence with validation. I excluded test-overlapping sentences from train and validation, and removed all original validation-overlapping sentences from train. Test annotation content was not used for cleaning; only the sentence key was used.

### Observed label noise

Examples below come from the actual training archive. The source IDs are zero-based. More structural examples (including original tag sequences) are preserved in [dataset_audit.json](results/dataset_audit.json).

| Training source row | Observed issue | Decision |
|---|---|---|
| 1 | `मध्य रेलवे एवं पश्चिम रेलवे` annotated as one ORG span; likely two organisations joined by a conjunction. `बांद्रा` and `टर्मिनस` are separate B-LOC labels. | Possible merged/fragmented spans; avoid wholesale heuristic relabeling because some multi-word names legitimately contain conjunctions. |
| 2 | `भारतीय अंतरिक्ष अनुसंधान संगठन` is tagged ORG while `इसरो` is untagged. | Possible missed acronym; retain unless reliable correction is available. |
| 334 | `हैदराबाद` has B-LOC followed by I-ORG for the next word. | Invalid BIO type transition; remove structurally invalid training rows. |
| 535 | After the person span `महबूबा मुफ्ती`, the next word has I-LOC despite no valid LOC continuation. | Invalid BIO continuation; remove. |

There were 1,406 training sentence groups with inconsistent tag sequences. Some tag disagreements may reflect different tokenization of the same normalized sentence. I removed all rows in conflicting groups rather than arbitrarily choosing one label. The remaining projected labels can still contain semantic errors. I did not hand-relabel the million-row pool.

### Sequential filtering

Counts are sequential, meaning a row that satisfies several rules is assigned to the first applicable exclusion. The raw audit counts therefore need not equal removal counts below.

| Filter | Train removed | Validation removed |
|---|---:|---:|
| Invalid or empty sentence | 0 | 0 |
| Test overlap | 21 | 357 |
| Original validation overlap (train only) | 722 | 0 |
| Malformed annotation | 0 | 0 |
| Invalid BIO or unknown tag | 3,822 | 56 |
| Conflicting annotation group (train only) | 2,929 | 0 |
| Repeated validation group (whole group) | 0 | 10 |
| Punctuation-only entity | 110 | 2 |
| Duplicate remaining sentence | 22,253 | 0 |

After these rules, 955,930 train rows (29,857 removed) and 13,035 validation rows (425 removed) were eligible. I used uniform reservoir sampling (seed 42) over the entire eligible pool, drawing 6,500 train and 1,500 validation candidates. I then measured full system + user + assistant chat sequence lengths, excluding 84 train and 18 validation candidate rows above 512 tokens. These are candidate-level exclusions, not exclusions from the original full dataset.

The candidate training length mean was 220.35 tokens, 95th percentile 391 and maximum 833. This justified the 512-token training cap on the free GPU. Accepted candidates were deterministically shuffled and sliced into 5,000 train, its first 2,500 as ablation, and 500 validation (validation shuffle seed 43). No-entity sentences were retained instead of deleting all negative instances.

| Final subset | Sentences | PER entities | ORG entities | LOC entities | No-entity sentences |
|---|---:|---:|---:|---:|---:|
| Main train | 5,000 | 3,653 | 3,347 | 3,440 | 449 |
| Ablation train | 2,500 | 1,857 | 1,644 | 1,721 | 212 |
| Validation | 500 | 366 | 307 | 370 | 55 |

The original run checked zero duplicate rows within each selected set, exact nesting of the ablation subset, and zero train–validation, train–test and validation–test normalized-key intersections. Actual output statistics and filter counts are preserved in [data preparation report](results/data_preparation.json). No test rows are in the published dataset configurations.

### BIO conversion and output format

A B-tag opens a span, a matching I-tag extends it, and O or a new B-tag closes it. Input sentences and span text are formed by joining raw tokens with spaces. The exact task format is:

```json
{"entities":[{"text":"विराट कोहली","type":"PER"},{"text":"दिल्ली","type":"LOC"}]}
```

An empty entity list is `{"entities":[]}`. The JSONL training data records the original row ID, sentence string and compact target JSON string.

## 4. Model and tokenizer

- [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), base model revision `7ae557604adf67be50417f59c2c2f167def9a775`.
- Model card: 0.49B total parameters, Apache-2.0. Runtime measurement: 494,032,768 parameters.
- Reasoning: a small existing chat model with multilingual and structured-output capabilities allowed two LoRA runs within free-tier limits. The model fits in FP16 without a 4-bit quantization stack.
- Tokenizer: Qwen2Tokenizer, vocabulary size 151,643. Measured independently on the original 867 test sentences without the system prompt or outputs.

| Hindi tokenization metric | Value |
|---|---:|
| Mean tokens/sentence | 102.36 |
| Median | 93 |
| 95th percentile | 218 |
| Maximum | 448 |
| Tokens/whitespace word | 4.46 |

The tokens-per-word ratio shows substantial Hindi subword fragmentation, not unusually efficient tokenization. The model was selected primarily for compact size and JSON instruction following; I did not benchmark a competing tokenizer, so I do not claim Qwen is the most efficient model for Hindi. I measured sequence lengths to keep compute manageable.

## 5. Training protocol

The baseline used the standard chat template and a zero-shot prompt. Both trained models used the same prompt and target format, with system/user/padding labels masked to -100 (only assistant response tokens contributed directly to loss). Dynamic right padding to multiples of eight was used in training; left padding for generation. The boundary-prefix check reported zero adjustments in the original run.

| Setting | Value |
|---|---|
| Hardware | Kaggle Tesla T4, 14.56 GiB visible per GPU; one GPU used |
| Base precision | FP16 (T4 compute capability 7.5; native BF16 not supported) |
| Adapter precision | FP32 |
| Adapter parameters | 8,798,208 of 502,830,976 total with adapters (1.7497%) |
| LoRA | rank 16, alpha 32, dropout 0.05 |
| Target modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| Optimizer | AdamW, constant LR 2e-4, weight decay 0.01 |
| Microbatch / accumulation | 4 / 4 (nominal effective batch 16) |
| Epochs / seed | 2 / 42 |
| Gradient clipping | 1.0 after FP16 gradient unscaling |
| Maximum sequence length | 512 |
| Validation | 500 examples; minimum token-weighted assistant-response validation loss |

The optimizer accumulates microbatch mean losses; logged epoch and validation losses are token-weighted. The final partial accumulation group is adjusted to its actual size. FP16 AMP gradient scaling maintained numerical stability; two attempted optimizer updates were skipped in the main run and none in the ablation.

![Training and validation losses](figures/loss_curves.png)

| Experiment | Epoch | Train loss | Validation loss | Selected |
|---|---:|---:|---:|---|
| LoRA-5000 | 1 | 0.1366 | 0.1135 | No |
| LoRA-5000 | 2 | 0.0859 | 0.1015 | Yes |
| LoRA-2500 | 1 | 0.1576 | 0.1206 | Yes |
| LoRA-2500 | 2 | 0.0931 | 0.1219 | No |

| Experiment | Training-phase time | Peak allocated GPU memory | Optimizer step attempts |
|---|---:|---:|---:|
| LoRA-5000 | 15.15 min | 8.98 GiB | 626 |
| LoRA-2500 | 7.92 min | 8.98 GiB | 314 |

Combined measured training-phase duration was 23.07 minutes (includes epoch validation and checkpoint saves). Baseline and both adapter full-test inference runs totalled about 21.29 minutes, making measured training plus generation roughly 44.36 minutes. These are timed phases, not total Kaggle allocation time: downloads, model loading, setup and idle time are excluded. All compute was free-tier.

## 6. Scorer and inference

The following fixed system instruction was used for all experiments:

> Extract named entities from Hindi sentences. Return only a valid JSON object with an entities array. Each entity must have text and type. Allowed types: PER (person), ORG (organisation), LOC (location). Copy the entity text exactly from the input sentence. If no entities are present, return {"entities":[]}.

Generation: greedy decoding, original model chat template, batch size 16, FP16 base, left padding, 384 maximum new tokens (budget selected from training/validation target lengths), EOS from the model's configuration. No test-tuned prompt, constrained decoding, fuzzy matching, or entity repair is applied.

Matching is exact on (type, entity string) after NFC and collapsing whitespace; it is case- and punctuation-sensitive. Matching uses a multiset per sentence/type: repeated correct mentions count as separate occurrences, unmatched duplicates count as FP. With no offsets the scorer cannot distinguish two identical textual mentions by their positions. Wrong type or partial span is FP plus FN. A response must parse as a single JSON object with exactly an entities list; each item must contain exactly nonblank string text and one of PER/ORG/LOC. Duplicate object keys are rejected. Invalid outputs count as an empty entity list (and separately as invalid JSON). A hallucinated nonempty string is schema-valid but can be a false positive. Precision = TP/(TP+FP); recall = TP/(TP+FN); F1 = 2TP/(2TP+FP+FN). Zero denominators return zero.

Seven test rows had an inconsistent I-tag; the same deterministic I-to-B boundary interpretation was applied for all three model scores. Three empty input rows are retained, as is the one nonempty duplicate group. The original source archive and scorer are public so the reviewer can compare the policy with their own evaluator.

[`predictions.jsonl`](predictions.jsonl) contains exactly 867 schema-valid JSON objects in original test order, one per row. All raw outputs are separately preserved in `results/*_raw.jsonl`; an invalid raw output is not silently repaired but is represented as an empty prediction for scoring.

## 7. Error analysis

A seeded random sample of 30 distinct erroneous test **sentences** was drawn uniformly from the 640 erroneous sentences. I reviewed the AI-assisted categories against actual predictions and gold spans. Each sentence receives one primary category with secondary problems documented in notes; the counts are not a distribution over every entity-level error.

| Primary category | Count | Hypothesized next fix |
|---|---:|---|
| Multiple errors | 9 | More reliable entity-dense examples; jointly improve coverage and boundary supervision |
| False positive | 7 | Hard negative common nouns, out-of-taxonomy events, empty-input examples |
| Missed entity | 6 | Better coverage of acronyms, initialed names, institutions and repeated mentions |
| Boundary error | 5 | Complete hyphenated/multi-token names and consistent honorific rules |
| Type confusion | 3 | Contextual classification of publishers, parties and acronyms |

Examples: test row 216 extracts only अमेरिका rather than संयुक्त राज्य अमेरिका; row 331 generates कोल for an empty sentence; row 778 types यूएन as PER instead of ORG; row 47 extracts only 2 of 10 gold mentions. Test row 337's reference person span contains only जिंदल although the sentence includes अभिमन्यु जिंदल, a possible annotation ambiguity. I have not altered the gold reference after reviewing these cases.

The complete [review worksheet](results/manual_error_analysis.csv) records the actual sentence, gold, prediction, missing/extra entities, primary category, explanation, and proposed fix for all 30. [error_summary.json](results/error_summary.json) contains the category counts.

## 8. What did not work; limitations and next steps

- Zero-shot extraction was weak (9.76% F1) even when output was valid; the baseline is not a competitive external Hindi NER benchmark.
- A torchao compatibility problem prevented the initial training attempt. The notebook records removing torchao from the disposable Kaggle environment before continuing; the original exception traceback was not retained, so no more specific cause is claimed.
- In the 2,500-row run, epoch 2 training loss fell but validation loss rose from 0.1206 to 0.1219; the epoch 1 checkpoint was retained. This is consistent with possible overfitting.
- Structural rules cannot identify all wrong semantic spans or omitted names. Label noise, ambiguous gold spans, the small model, and subword fragmentation likely limit performance; these are hypotheses, not experimentally isolated causes.
- Only a single training seed was used; bootstrap CIs are conditional on these trained models. No claim is made that the observed gain is robust across all training seeds or domains. No external comparison or cross-language transfer experiment has been run.

With one additional week, I would independently annotate a small random validation subset, inspect noise-filter precision/recall, test matched-size filtered vs unfiltered data, compare tokenizer efficiency on non-test data, repeat training with multiple seeds, and evaluate constrained JSON decoding separately from extraction quality. With a larger GPU, I would increase dataset size, test larger allowed models or architectures, use more seeds, and evaluate on an additional held-out corpus without tuning on this test set.

## 9. Reproduce the results

The submitted notebook is the original executed experiment notebook, with pinned upstream revisions and account/publishing cells removed. Its recorded outputs and the raw artifacts are retained. The Python modules are a CLI refactoring of those notebook cells, not a new training experiment. Recorded results are stored separately from new runs in `runs/`, which is gitignored.

Tested environment in the original Kaggle run: Python 3.13.18, PyTorch 2.11.0+cu130, Transformers 5.20.2, PEFT 0.21.2. Other dependencies were not version-logged, so they are not claimed to be exactly pinned. Use the same CUDA-capable PyTorch build and T4 for the closest numerical match; library/hardware differences can affect generation. Do not inadvertently install CPU-only PyTorch for GPU reproduction.

### A. Quick integrity checks (CPU, no model download)

```bash
python -m pip install -r requirements-cpu.txt
python -m unittest discover -s tests -v
python -m src.verify
python -m src.bootstrap
```

The offline verifier checks raw-output parsing, the 867-row order, aggregate counts, consistency of gold entity counts across models, and the 30 saved gold snippets. The bootstrap script recomputes all confidence intervals directly from stored per-row counts. Its output should match `results/bootstrap_results.json`.

### B. Independently re-score saved predictions (no GPU)

```bash
python -m pip install huggingface_hub
python -m src.verify --full
```

This downloads the pinned upstream ZIP (about 82 MB) and reconstructs all gold entities using the documented test policy. It independently compares the per-row scores with the recorded reports. If you already have that archive, use `python -m src.verify --archive /path/to/hi_IndicNER_v1.0.zip`.

### C. Reproduce inference using the published trained adapter (GPU)

Use a Kaggle or Colab GPU session with internet enabled. On a matching CUDA environment, install `requirements.txt`. If a torchao compatibility error occurs, remove that optional package only in the disposable environment (as in the original run).

```bash
python -m pip install -r requirements.txt
python reproduce.py --experiment main
```

The script downloads the pinned base model, the published adapter and the original test dataset; verifies adapter SHA-256 against the original trained files, uses the same prompt and decoding, then writes `runs/reproduced/predictions.jsonl`, `main_5000_raw.jsonl` and `main_5000_results.json`. Reference F1 is 56.06%; expected 867 outputs and 0 invalid JSON on the original environment. To run every experiment: `python reproduce.py --experiment all`. To recompute uncertainty from fresh outputs, run `python -m src.bootstrap --results runs/reproduced`.

### D. Rebuild data and retrain from scratch (not required to re-score)

```bash
python -m src.prepare_data
python -m src.verify --full --data-dir runs/prepared
python -m src.train --data-dir runs/prepared --experiment both
python reproduce.py --experiment main --local-adapter runs/training/main_5000/best_adapter
```

The preparation script performs the original full audit and deterministic sampling. Alternatively, download the published prepared data with `python -m src.download_data` (hash-verified) and run the same training command. The raw source archive must be kept separate from the selected splits. All results from new runs are written outside the reported artifacts.

The error sample can be regenerated using `python -m src.error_analysis`, then reviewed against the saved human-verified categories.

### Repository contents

- `src/prepare_data.py`, `src/common.py`: audit, cleaning, split leakage detection, BIO conversion and sampling.
- `src/train.py`: assistant-masked LoRA training with validation-only checkpoint selection.
- `src/scorer.py`, `src/inference.py`, `src/evaluate.py`, `reproduce.py`: strict scoring and regeneration using published adapters.
- `src/bootstrap.py`, `src/verify.py`, `src/error_analysis.py`: uncertainty, integrity, and reproducible error sampling.
- `notebooks/HindiNER_Lab.ipynb`: original experimental code and recorded outputs.
- `results/`: raw predictions, detailed scoring reports, training histories/logs, audit, filtering statistics, confidence intervals, checksums and manual error analysis.
- `predictions.jsonl`: mandatory fine-tuned predictions, all 867 rows in original test order.

Packaging validation: synthetic unit tests passed; the saved prediction and count integrity checks passed for all three models; the 30 reviewed gold snippets were independently re-scored; all bootstrap intervals were recomputed exactly. The standalone scripts were syntax-checked. GPU training and published-model regeneration were not rerun during packaging, and a full independent gold re-score requires fetching the original upstream archive (not included). The reported results are the original Kaggle measurements, not invented packaging outputs.

## 10. References and acknowledgment

- Mhaske et al., *Naamapadam: A Large-Scale Named Entity Annotated Data for Indic Languages*, ACL 2023. [Paper](https://arxiv.org/abs/2212.10168), [Dataset card](https://huggingface.co/datasets/ai4bharat/naamapadam).
- [Qwen2.5-0.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*. [Paper](https://arxiv.org/abs/2106.09685).
- [Hugging Face PEFT documentation](https://huggingface.co/docs/peft/) and [Transformers documentation](https://huggingface.co/docs/transformers/).
- [PyTorch automatic mixed precision examples](https://docs.pytorch.org/docs/stable/notes/amp_examples.html).
- OpenAI ChatGPT assisted with experiment design, code, debugging, error-category proposals, report writing and refactoring of the notebook into this repository. I executed the experiments in Kaggle, recorded the results, and personally verified the error-analysis classifications with AI assistance. No external results were copied.

Source data and base model retain their upstream licensing terms; this assessment repository does not claim to relicense them.
