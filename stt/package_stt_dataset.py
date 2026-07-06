"""
package_stt_dataset.py
======================
Packages the augmented STT dataset for Colab fine-tuning.
Auto-detects JSONL-only mode when WAVs or disk space is low.

Usage:
    python stt/package_stt_dataset.py
"""

import os
import shutil
import zipfile
from pathlib import Path

DATASET_DIR = Path(__file__).parent / "dataset"
ZIP_NAME = "stt_dataset_for_colab.zip"


def main():
    zip_path = Path(__file__).parent / ZIP_NAME

    print("=" * 55)
    print("Packaging STT dataset for Colab fine-tuning")
    print("=" * 55)

    if not DATASET_DIR.exists():
        print(f"ERROR: Dataset directory not found at {DATASET_DIR}")
        return

    usage = shutil.disk_usage(Path(__file__).parent)
    free_mb = usage.free / 1e6
    print(f"  Free space: {free_mb:.0f} MB")

    # Check if WAVs exist and if we have space for them
    wav_count = sum(1 for _ in DATASET_DIR.rglob("*.wav"))
    jsonl_only = wav_count == 0
    if wav_count > 0:
        est_zip_mb = wav_count * 192 / 1024 * 0.8
        if free_mb < est_zip_mb:
            print(f"  ⚠ {wav_count} WAVs found but only {free_mb:.0f} MB free")
            print(f"  → Switching to JSONL-only mode")
            jsonl_only = True

    file_count = 0
    total_mb = 0

    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(DATASET_DIR):
            for f in sorted(files):
                if f == "transcripts.json":
                    continue
                fpath = os.path.join(root, f)
                if jsonl_only and not f.endswith('.jsonl'):
                    continue
                if not jsonl_only and not (f.endswith('.wav') or f.endswith('.jsonl')):
                    continue
                arcname = os.path.relpath(fpath, DATASET_DIR.parent)
                zf.write(fpath, arcname)
                file_count += 1
                total_mb += os.path.getsize(fpath) / 1e6

    size_mb = os.path.getsize(zip_path) / 1e6
    print(f"  Mode:    {'JSONL only' if jsonl_only else 'WAVs + JSONL'}")
    print(f"  Files:   {file_count}")
    print(f"  Size:    {size_mb:.1f} MB")
    print(f"\n  Created: {zip_path}")


if __name__ == "__main__":
    main()
