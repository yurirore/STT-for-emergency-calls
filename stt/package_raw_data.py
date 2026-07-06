"""
package_raw_data.py
====================
Packages raw audio data for upload to Google Colab.

Creates:
    stt/raw_data_for_colab.zip      — labeled_by_keyword/ + test clips
                                    (~250-350 MB depending on compression)

Usage:
    python stt/package_raw_data.py

Then upload the zip to your Google Drive at:
    drive/MyDrive/emergency_stt/raw_data_for_colab.zip
"""

import zipfile
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = Path(__file__).parent
ZIP_NAME = "raw_data_for_colab.zip"


def main():
    zip_path = OUTPUT_DIR / ZIP_NAME

    print("=" * 55)
    print("Packaging raw data for Colab upload")
    print("=" * 55)

    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        # 1. Labeled_by_keyword directory
        labeled_dir = PROJECT_ROOT / "labeled_by_keyword"
        if labeled_dir.exists():
            wav_count = 0
            for root, dirs, files in os.walk(labeled_dir):
                for f in sorted(files):
                    if f.endswith('.wav'):
                        fpath = os.path.join(root, f)
                        arcname = os.path.join("labeled_by_keyword",
                                                os.path.relpath(fpath, labeled_dir))
                        zf.write(fpath, arcname)
                        wav_count += 1
            print(f"  Added {wav_count} WAVs from labeled_by_keyword/")
        else:
            print(f"  WARNING: {labeled_dir} not found!")

        # 2. Test clips (from testcase2/)
        testcase2 = PROJECT_ROOT / "testcase2"
        test_clips = [
            "test_collapse_clean_env.wav",
            "test_collapse_construction_env.wav",
            "test_collapse_cafe_env.wav",
        ]
        for clip in test_clips:
            clip_path = testcase2 / clip
            if clip_path.exists():
                zf.write(str(clip_path), clip)
                print(f"  Added test clip: {clip}")
            else:
                print(f"  WARNING: Test clip not found: {clip_path}")

    size_mb = os.path.getsize(zip_path) / 1e6
    print(f"\n  Created: {zip_path}")
    print(f"  Size:    {size_mb:.1f} MB")
    print(f"\nUpload this to your Google Drive at:")
    print(f"  drive/MyDrive/emergency_stt/{ZIP_NAME}")


if __name__ == "__main__":
    main()
