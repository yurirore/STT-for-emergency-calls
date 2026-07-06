"""
evaluate_stt.py
===============
Compares off-the-shelf Whisper vs fine-tuned Whisper on real emergency
sentence clips across three noise conditions.

Usage:
    # Compare vanilla Whisper variants
    python evaluate_stt.py --model tiny

    # Compare fine-tuned model (after training)
    python evaluate_stt.py --model stt/models/fine_tuned/final

Output:
    stt/results/  — JSON results file + summary table
"""

import argparse
import json
import os
import time
from pathlib import Path

import jiwer
import librosa
import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

# ── Paths ──
PROJECT_ROOT = Path(__file__).resolve().parent.parent
STT_DIR = Path(__file__).parent
RESULTS_DIR = STT_DIR / "results"

TEST_FILES = [
    ("Clean lab", str(PROJECT_ROOT / "testcase2" / "test_collapse_clean_env.wav")),
    ("Construction noise",
     str(PROJECT_ROOT / "testcase2" / "test_collapse_construction_env.wav")),
    ("Cafe noise", str(PROJECT_ROOT / "testcase2" / "test_collapse_cafe_env.wav")),
]

# What the speaker is actually saying in the test clips
# (approximate ground truth — based on listening to the clips)
GROUND_TRUTH = (
    "hey please help me an old man has collapsed at the platform"
)

SR = 16000


def transcribe(model, processor, audio_path: str, device: str) -> str:
    """Transcribe a single audio file."""
    audio, _ = librosa.load(audio_path, sr=SR)

    # Whisper expects 30-second chunks
    if len(audio) > SR * 30:
        audio = audio[:SR * 30]

    inputs = processor(audio, sampling_rate=SR,
                       return_tensors="pt").input_features.to(device)

    with torch.no_grad():
        predicted_ids = model.generate(inputs)

    transcription = processor.batch_decode(predicted_ids,
                                           skip_special_tokens=True)[0]
    return transcription.strip().lower()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="tiny",
                        help="Model name or path (default: tiny)")
    parser.add_argument("--reference", type=str, default=None,
                        help="Ground truth text file (optional)")
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load model
    model_name_or_path = args.model
    if model_name_or_path in ["tiny", "base", "small", "medium", "large",
                               "large-v2", "large-v3"]:
        model_name_or_path = f"openai/whisper-{model_name_or_path}"

    print(f"\nLoading model: {model_name_or_path}")
    start = time.time()

    processor = WhisperProcessor.from_pretrained(model_name_or_path)
    model = WhisperForConditionalGeneration.from_pretrained(model_name_or_path)
    model.to(device)
    model.eval()

    # Disable caching for consistent eval
    model.config.use_cache = False

    load_time = time.time() - start
    print(f"  Loaded in {load_time:.1f}s")

    # Run inference
    print(f"\n{'Condition':25s}  {'WER':>8s}  {'Time':>8s}  {'Transcript'}")
    print("-" * 80)

    results = []
    total_wer = 0

    for label, path in TEST_FILES:
        if not os.path.exists(path):
            print(f"  {label:25s}  ⚠  File not found")
            continue

        start = time.time()
        transcript = transcribe(model, processor, path, device)
        infer_time = time.time() - start

        wer = jiwer.wer(GROUND_TRUTH, transcript)
        total_wer += wer

        print(f"  {label:25s}  {wer:.2%}    {infer_time:.1f}s")
        print(f"  {'':25s}  \"{transcript[:120]}\"")
        print()

        results.append({
            "condition": label,
            "wer": wer,
            "transcript": transcript,
            "inference_time_s": infer_time,
        })

    avg_wer = total_wer / len(results)
    print(f"  {'Average WER':25s}  {avg_wer:.2%}")

    # Save results
    model_type = Path(args.model).stem if Path(args.model).exists() else args.model
    result_file = RESULTS_DIR / f"stt_results_{model_type}.json"
    summary = {
        "model": model_name_or_path,
        "results": results,
        "average_wer": avg_wer,
    }
    with open(result_file, "w") as fp:
        json.dump(summary, fp, indent=2)
    print(f"\nResults saved to: {result_file}")


if __name__ == "__main__":
    main()
