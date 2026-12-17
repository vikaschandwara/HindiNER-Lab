"""Shared pinned data/model identifiers and original BIO utilities."""
import json, zipfile, hashlib, unicodedata
from collections import Counter
from pathlib import Path

DATASET_ID = "ai4bharat/naamapadam"
DATASET_REVISION = "9d4f21ac57d11ed4f9ea64854fdc9f5618e61acc"
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
MODEL_REPO = "vikaschandwara/HindiNER-Qwen2.5-0.5B"
DATASET_REPO = "vikaschandwara/naamapadam-hi-processed"
SEED = 42
ENTITY_TYPES = {"PER", "ORG", "LOC"}
VALID_TAGS = {"O","B-PER","I-PER","B-ORG","I-ORG","B-LOC","I-LOC"}
SPLIT_FILES = {"train":"hi_train.json","validation":"hi_val.json","test":"hi_test.json"}
EXPECTED_COUNTS = {"train":985787,"validation":13460,"test":867}
MAX_SEQUENCE_LENGTH = 512
BATCH_SIZE = 16
MAX_NEW_TOKENS = 384

def download_archive():
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=DATASET_ID, repo_type="dataset",
        filename="data/hi_IndicNER_v1.0.zip", revision=DATASET_REVISION)

def read_jsonl(path):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]

def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False)+"\n")

def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")

def iter_rows(archive_path, split):
    filename = SPLIT_FILES[split]
    with zipfile.ZipFile(archive_path) as archive:
        member = next(name for name in archive.namelist() if name.rsplit("/",1)[-1]==filename)
        with archive.open(member) as file:
            for line in file:
                if line.strip():
                    yield json.loads(line)

def normalize_sentence(words):
    """Conservative normalization for leakage detection."""

    text = unicodedata.normalize("NFC", " ".join(words))

    # Ignore whitespace differences but preserve
    # punctuation, spelling and case.
    return "".join(text.split())

def sentence_key(words):
    """Generate a deterministic sentence identifier."""

    normalized = normalize_sentence(words)

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).digest()

def valid_bio_sequence(tags):
    """Check whether every I-tag follows the correct entity."""

    previous = "O"

    for tag in tags:

        if tag not in VALID_TAGS:
            return False

        if tag.startswith("I-"):

            entity_type = tag[2:]

            if previous not in {
                f"B-{entity_type}",
                f"I-{entity_type}"
            }:
                return False

        previous = tag

    return True

def bio_to_json(words, tags):

    if len(words) != len(tags):
        raise ValueError("Token/tag length mismatch")

    if not valid_bio_sequence(tags):
        raise ValueError("Invalid BIO sequence")

    entities = []
    current_words = []
    current_type = None

    def flush():
        nonlocal current_words, current_type

        if current_words:
            entities.append({
                "text": " ".join(current_words),
                "type": current_type
            })

        current_words = []
        current_type = None

    for word, tag in zip(words, tags):

        if tag == "O":
            flush()

        elif tag.startswith("B-"):
            flush()
            current_type = tag[2:]
            current_words = [word]

        elif tag.startswith("I-"):
            current_words.append(word)

    flush()

    return {"entities": entities}

SYSTEM_PROMPT = (
    "Extract named entities from Hindi sentences. "
    "Return only a valid JSON object with an entities array. "
    "Each entity must have text and type. "
    "Allowed types: PER (person), ORG (organisation), "
    "LOC (location). Copy the entity text exactly from "
    "the input sentence. If no entities are present, "
    'return {"entities":[]}.'
)


def make_messages(sentence, target=None):

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": sentence
        }
    ]

    if target is not None:

        messages.append({
            "role": "assistant",
            "content": target
        })

    return messages


def load_test(archive_path):
    test_data = []
    test_structure_stats = Counter()

    for row_id, row in enumerate(iter_rows(archive_path, "test")):

        words = row["words"]
        tags = row["ner"]

        assert isinstance(words, list)
        assert isinstance(tags, list)
        assert all(isinstance(w, str) for w in words)
        assert len(words) == len(tags)
        assert all(tag in VALID_TAGS for tag in tags)

        sentence = " ".join(words)

        if not sentence.strip():
            test_structure_stats["empty_sentences"] += 1

        # Handle an unexpected orphan I-tag consistently
        # using the conventional I-to-B boundary rule.
        repaired_tags = []
        previous = "O"
        repaired = False

        for tag in tags:

            if (
                tag.startswith("I-")
                and previous not in {
                    "B-" + tag[2:],
                    "I-" + tag[2:]
                }
            ):
                tag = "B-" + tag[2:]
                repaired = True

            repaired_tags.append(tag)
            previous = tag

        if repaired:
            test_structure_stats["repaired_bio_rows"] += 1

        test_data.append({
            "row_id": row_id,
            "sentence": sentence,
            "gold": bio_to_json(words, repaired_tags)
        })

    assert len(test_data) == 867

    print("Test rows:", len(test_data))
    print("Structural observations:", dict(test_structure_stats))
    print("Original test order preserved.")
    return test_data, dict(test_structure_stats)
