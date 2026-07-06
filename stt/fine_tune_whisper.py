"""
fine_tune_whisper.py
====================
Fine-tunes Whisper small on noisy emergency audio data.

Designed for GPU execution (Colab, local GPU, or cloud).

Usage:
    # On a machine with GPU:
    python fine_tune_whisper.py --dataset stt/dataset --output stt/models/fine_tuned

    # On Colab (after mounting drive):
    !python fine_tune_whisper.py --dataset drive/MyDrive/emergency_stt/dataset

Expected runtime:
    - Colab T4 GPU: ~4-6 hours
    - Colab A100:   ~1-2 hours
    - Local RTX 3060: ~3-5 hours

Output:
    stt/models/fine_tuned/checkpoint-xxx/   — model checkpoints
    stt/models/fine_tuned/final/             — final model for inference
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset, Audio, load_dataset
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    WhisperFeatureExtractor,
    WhisperTokenizer,
)


# ── Configuration ──
MODEL_NAME = "openai/whisper-small"        # 244M params — good balance
OUTPUT_DIR = Path(__file__).parent / "models" / "fine_tuned"
DATASET_DIR = Path(__file__).parent / "dataset"

# Training params
PER_DEVICE_BATCH_SIZE = 16
GRADIENT_ACCUMULATION_STEPS = 1
MAX_STEPS = 4000                            # ~4-6 hours on T4
WARMUP_STEPS = 500
LEARNING_RATE = 1e-5
LOGGING_STEPS = 100
EVALUATION_STEPS = 500
SAVE_STEPS = 500

# Audio
SR = 16000


def load_jsonl_dataset(jsonl_path: str | Path) -> Dataset:
    """Load a JSONL file as a HuggingFace Dataset."""
    data = {"audio": [], "text": []}
    with open(jsonl_path, "r") as fp:
        for line in fp:
            entry = json.loads(line)
            data["audio"].append(entry["audio_path"])
            data["text"].append(entry["text"])

    dataset = Dataset.from_dict(data)
    dataset = dataset.cast_column("audio", Audio(sampling_rate=SR))
    return dataset


def prepare_dataset(batch, processor, feature_extractor):
    """Process audio and text into model-ready format."""
    # Load and resample audio
    audio = batch["audio"]["array"]
    if len(audio) > SR * 30:  # Whisper handles up to 30s
        audio = audio[:SR * 30]

    # Extract log-mel spectrogram features
    batch["input_features"] = feature_extractor(
        audio, sampling_rate=SR, return_tensors="pt"
    ).input_features[0]

    # Encode target text
    batch["labels"] = processor.tokenizer(
        batch["text"], return_tensors="pt", padding=True, truncation=True
    ).input_ids[0]

    return batch


def main():
    print("=" * 55)
    print("Whisper Fine-Tuning for Noisy Emergency STT")
    print("=" * 55)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # 1. Load processor, feature extractor, tokenizer
    print(f"\nLoading Whisper model: {MODEL_NAME}")
    processor = WhisperProcessor.from_pretrained(MODEL_NAME)
    feature_extractor = WhisperFeatureExtractor.from_pretrained(MODEL_NAME)
    tokenizer = WhisperTokenizer.from_pretrained(MODEL_NAME)

    # 2. Load datasets
    print("\nLoading datasets...")
    train_path = DATASET_DIR / "train.jsonl"
    test_path = DATASET_DIR / "test.jsonl"

    if not train_path.exists():
        print(f"ERROR: Training data not found at {train_path}")
        print("Run stt/prepare_data.py first.")
        sys.exit(1)

    train_dataset = load_jsonl_dataset(train_path)
    test_dataset = load_jsonl_dataset(test_path) if test_path.exists() else None

    print(f"  Train samples: {len(train_dataset)}")
    if test_dataset:
        print(f"  Test samples:  {len(test_dataset)}")

    # 3. Apply preprocessing
    print("\nPreprocessing audio...")
    train_dataset = train_dataset.map(
        lambda x: prepare_dataset(x, processor, feature_extractor),
        remove_columns=["audio", "text"],
    )

    if test_dataset:
        test_dataset = test_dataset.map(
            lambda x: prepare_dataset(x, processor, feature_extractor),
            remove_columns=["audio", "text"],
        )

    # 4. Load model
    print(f"\nLoading {MODEL_NAME} for fine-tuning...")
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME)
    model.config.forced_decoder_ids = None   # Allow language-agnostic
    model.config.suppress_tokens = []

    # Freeze encoder? No — fine-tune full model for domain adaptation
    # (freezing encoder works for same-domain, but emergency audio is very
    #  different from Whisper's training data, so full fine-tune is better)

    # Count trainable parameters
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {trainable:,}")

    # 5. Training arguments
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(OUTPUT_DIR),
        per_device_train_batch_size=PER_DEVICE_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        warmup_steps=WARMUP_STEPS,
        max_steps=MAX_STEPS,
        logging_steps=LOGGING_STEPS,
        eval_strategy="steps" if test_dataset else "no",
        eval_steps=EVALUATION_STEPS if test_dataset else None,
        save_steps=SAVE_STEPS,
        predict_with_generate=True,
        generation_max_length=225,
        fp16=torch.cuda.is_available(),
        report_to=["tensorboard"],
        push_to_hub=False,
        dataloader_num_workers=2,
        remove_unused_columns=False,
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_dataset,
        eval_dataset=test_dataset if test_dataset else None,
        processing_class=processor.tokenizer,
        data_collator=None,  # default collator works
    )

    # 6. Train
    print("\n" + "=" * 55)
    print("Starting training...")
    print(f"  Max steps: {MAX_STEPS}")
    print(f"  Batch size: {PER_DEVICE_BATCH_SIZE}")
    print(f"  Learning rate: {LEARNING_RATE}")
    print(f"  Output: {OUTPUT_DIR}")
    print("=" * 55)

    trainer.train()

    # 7. Save final model
    final_dir = OUTPUT_DIR / "final"
    model.save_pretrained(str(final_dir))
    processor.save_pretrained(str(final_dir))
    print(f"\nFinal model saved to: {final_dir}")
    print("Done!")


if __name__ == "__main__":
    main()
