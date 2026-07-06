"""
make_clean_dataset.py
=====================
Creates a minimal STT fine-tuning dataset with just clean audio + transcripts.
No noise augmentation — just the original labeled_by_keyword clips.

This avoids all the --skip-aug-write / disk space / path issues.

Usage:
    python stt/make_clean_dataset.py
    python stt/package_stt_dataset.py   # packages for Colab
"""

import json
import os
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = Path(__file__).parent / "dataset"
TEST_SPLIT = 0.1
SEED = 42


def main():
    random.seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    transcripts_path = OUTPUT_DIR / "transcripts.json"
    if not transcripts_path.exists():
        print(f"ERROR: transcripts.json not found at {transcripts_path}")
        print("Run the Colab notebook to transcribe first, or place the file here.")
        return

    with open(transcripts_path) as fp:
        transcripts = json.load(fp)

    print(f"Loaded {len(transcripts)} transcripts")

    entries = list(transcripts.items())
    random.shuffle(entries)
    split_idx = int(len(entries) * (1 - TEST_SPLIT))

    train_samples = []
    test_samples = []

    for idx, (rel_path, text) in enumerate(entries):
        wav_path = PROJECT_ROOT / rel_path
        if not wav_path.exists():
            continue

        # Use relative path for Colab compatibility
        audio_path = str(wav_path.relative_to(PROJECT_ROOT))

        is_test = idx >= split_idx
        target = test_samples if is_test else train_samples

        target.append({
            "audio_path": audio_path,
            "text": text,
            "noise_type": "clean",
            "snr_db": None,
        })

        if (idx + 1) % 500 == 0:
            print(f"  [{idx+1}/{len(entries)}] — "
                  f"train: {len(train_samples)}, test: {len(test_samples)}")

    # Save JSONL
    def write_jsonl(samples, name):
        path = OUTPUT_DIR / name
        with open(path, "w") as fp:
            for s in samples:
                fp.write(json.dumps(s) + "\n")
        print(f"  Saved {len(samples)} samples to {path}")

    write_jsonl(train_samples, "train.jsonl")
    write_jsonl(test_samples, "test.jsonl")

    print(f"\n  Dataset ready!")
    print(f"  Train: {len(train_samples)} (clean only)")
    print(f"  Test:  {len(test_samples)} (clean only)")
    print(f"\n  Now run:  python stt/package_stt_dataset.py")
    print(f"  Then upload the zip to Colab.")


if __name__ == "__main__":
    main()
