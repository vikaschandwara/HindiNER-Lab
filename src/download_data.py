"""Download the published training files and verify their original SHA-256."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from .common import DATASET_REPO

def main():
    from huggingface_hub import HfApi, hf_hub_download
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="runs/prepared")
    p.add_argument("--revision", help="Optional dataset repo commit")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((Path(__file__).resolve().parents[1]/"results/dataset_sha256.json").read_text())
    revision = args.revision or HfApi().dataset_info(DATASET_REPO).sha
    for filename, checksum in manifest.items():
        path = Path(hf_hub_download(DATASET_REPO, filename=filename, repo_type="dataset", revision=revision))
        assert hashlib.sha256(path.read_bytes()).hexdigest() == checksum, filename
        shutil.copy2(path, out/filename)
        print("Verified", filename)
    print("Dataset repository revision:", revision)

if __name__ == "__main__":
    main()
