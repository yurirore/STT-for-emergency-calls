# STT-for-Emergency-Calls

**Can fine-tuning Whisper on noise-augmented emergency audio make it robust to real-world chaos?**

Off-the-shelf Speech-to-Text models work well on clean audio, but emergency calls happen in the worst acoustic conditions: sirens wailing, crowd shouting, background chaos, wind, traffic. This project tests whether controlled noise augmentation — systematically degrading clean emergency audio with white, pink, and brown noise at varying SNR levels — can make Whisper robust enough for real emergency response use.

## The Problem

State-of-the-art STT models (Whisper, etc.) are trained primarily on clean, curated datasets — audiobooks, YouTube, podcasts. They degrade sharply in conditions like:

| Scenario | SNR (est.) | What Whisper hears |
|----------|-----------|-------------------|
| Quiet dispatch room | ~20 dB+ | Clear speech |
| Ambulance siren + radio chatter | ~5-10 dB | Speech partially masked |
| Fire scene with alarms & wind | ~0-5 dB | Speech heavily buried |
| Crowd chaos + shouting | ~0 dB | Noise dominates speech |

The question: **can fine-tuning on systematically noise-augmented emergency audio bridge this gap?**

## The Experiment

We designed a controlled experiment to measure and improve Whisper's robustness:

```
┌──────────────────────────────────────────────┐
│  1. Dataset: Real emergency dispatch calls    │
│     3,658 clips × 6 sec = 6.09 hours          │
│     59 keyword classes (fire, shoot, etc.)    │
└──────────────────┬───────────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────────┐
│  2. Transcribe: Whisper large-v3 (Colab)     │
│     → 3,658 pseudo-labels                    │
│     → transcripts.json (543 KB)              │
│                                              │
│     Baseline: Run vanilla Whisper on same    │
│     test set to measure "before" WER          │
└──────────────────┬───────────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────────┐
│  3. Augment: Add controlled noise             │
│                                              │
│     1 clean × 3 noises × 4 SNRs = 13×        │
│     → ~47,554 samples (~72+ hours)           │
│                                              │
│     Noise types: white / pink / brown         │
│     SNR levels:  0 / 5 / 10 / 15 dB          │
│     Test set: clean only (fair comparison)    │
└──────────────────┬───────────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────────┐
│  4. Fine-tune: Whisper small on noisy data    │
│     (244M params, requires GPU)               │
└──────────────────┬───────────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────────┐
│  5. Evaluate: Compare WER before vs after     │
│                                              │
│     Condition        | Vanilla | Fine-tuned  │
│     ─────────────────┼─────────┼──────────── │
│     Clean lab        |   ?%   |    ?%        │
│     Construction     |   ?%   |    ?%        │
│     Cafe noise       |   ?%   |    ?%        │
└──────────────────────────────────────────────┘
```

**Hypothesis**: Fine-tuning on noise-augmented data will preserve clean-audio accuracy while significantly reducing WER in noisy conditions — because the model learns to disentangle speech from additive noise during training.

---

## Status

| Stage | Status | Notes |
|-------|--------|-------|
| Raw dataset prepared | ✅ Done | 3,658 WAVs, 59 keyword classes, real emergency calls |
| Transcribed (Whisper large-v3) | ✅ Done | `transcripts.json` — all 3,658 clips pseudo-labeled |
| Clean-only JSONL created | ✅ Done | `make_clean_dataset.py` — ready for baseline eval |
| Noise augmentation script | ✅ Done | `augment_locally.py` — white/pink/brown × 0/5/10/15 dB SNR |
| Full augmentation run | ◻ Pending | Requires ~8 GB disk or `--skip-aug-write` mode |
| Fine-tune Whisper small | ◻ Pending | Requires GPU (Colab T4 ~4-6h) |
| Evaluate + compare WER | ◻ Pending | Baseline vs fine-tuned across noise conditions |

*This repo covers stages 1-3 (the completed experiment design, data, and augmentation toolkit). Stages 4-5 (compute-heavy fine-tuning and evaluation) are in progress locally.*

---

## Dataset

### Source

- **Origin**: 259 real emergency dispatch calls, segmented into 6-second clips
- **Count**: 3,658 WAV files
- **Duration**: 6.09 hours total audio
- **Format**: 16 kHz, mono, 16-bit PCM
- **Classes**: 59 emergency keywords (ambulance, fire, police, shoot, collapse, cardiac arrest, etc.)
- **Class distribution**: Imbalanced (1 to 853 clips per class — real-world distribution)

### Transcription

Each clip was transcribed with **Whisper large-v3** on a Colab T4 GPU (~20-40 min). The resulting `transcripts.json` contains 3,658 pseudo-labels — text transcriptions that serve as training targets for fine-tuning.

```json
{
  "labeled_by_keyword/ambulance/call_703_clip_200.wav": "any police bar, ems? i'm not sure. actually, i just saw a plane crash...",
  "labeled_by_keyword/shoot/call_267_clip_89.wav": "you're hiding and you don't see the shooter? i don't see him yet..."
}
```

### Noise Augmentation Design

Augmentation is applied **to the training set only**. The test set remains clean for a fair baseline comparison.

| Parameter | Values | Rationale |
|-----------|--------|-----------|
| White noise | Flat spectrum | Simulates electronic noise, radio static |
| Pink noise | 1/√f rolloff | Simulates natural ambience, wind, crowd murmur |
| Brown noise | 1/f rolloff | Simulates deep rumble, engines, structural noise |
| 0 dB SNR | Noise = speech level | Maximum challenge — speech barely audible |
| 5 dB SNR | Noise slightly below speech | Heavy real-world noise (siren in close proximity) |
| 10 dB SNR | Noise clearly below speech | Moderate real-world noise (busy roadway) |
| 15 dB SNR | Noise faint | Mild background conditions |

**Result**: 3,658 clips × (1 clean + 3 noises × 4 SNRs) = ~47,554 total training samples.

---

## Pipeline Scripts

```
stt/
├── augment_locally.py         # Noise augmentation (CPU, local)
├── make_clean_dataset.py      # Clean-only JSONL (no noise)
├── package_stt_dataset.py     # Zip dataset for Colab upload
├── package_raw_data.py        # Zip raw WAVs for Colab transcription
├── colab_stt_pipeline.ipynb   # End-to-end Colab notebook
├── fine_tune_whisper.py       # Whisper fine-tuning (GPU)
├── evaluate_stt.py            # WER comparison
├── dataset/
│   ├── transcripts.json       # Whisper large-v3 transcriptions
│   ├── train.jsonl            # Training samples (clean + noisy)
│   └── test.jsonl             # Held-out test samples (clean only)
└── stt_dataset_for_colab.zip  # Packaged dataset (generated)
```

### Key Script: `augment_locally.py`

The core of the experiment — takes a `transcripts.json` and produces a 13× expanded dataset with controlled noise mixing.

```bash
# Full mode: generates WAV files on disk (~8 GB)
python stt/augment_locally.py

# JSONL-only mode: saves ~8 GB by referencing original audio
python stt/augment_locally.py --skip-aug-write
```

### Key Script: `make_clean_dataset.py`

Minimal alternative for quick experiments — clean audio only, no augmentation.

```bash
python stt/make_clean_dataset.py
```

---

## How to Run (Local, CPU)

These steps are complete and reproducible on any machine:

```bash
# 1. Install dependencies
brew install ffmpeg
pip install openai-whisper librosa soundfile jiwer \
  "datasets<5.0.0" "transformers[torch]" "accelerate>=0.20.1"

# 2. Verify transcripts.json is in place
ls stt/dataset/transcripts.json

# 3. Generate noise-augmented dataset
python stt/augment_locally.py

# 4. (Optional) Create clean-only baseline dataset
python stt/make_clean_dataset.py

# 5. Package for upload
python stt/package_stt_dataset.py
```

---

## Up Next (Local / Pending)

The remaining stages require GPU hardware and are in progress locally:

- **Run full augmentation** — `augment_locally.py` to produce all 47,554 samples
- **Fine-tune Whisper small** — `fine_tune_whisper.py` on Colab T4 (~4-6h)
- **Evaluate** — `evaluate_stt.py` comparing:
  - Vanilla Whisper tiny vs small vs large-v3
  - Fine-tuned Whisper small
  - Across clean, construction noise, and cafe noise conditions

The final comparison table will show whether controlled noise augmentation actually improves real-world emergency STT — and by how much.

---

## Technical Notes

### Noise Generation (Synthetic)

All noise is generated mathematically — no real noise recordings needed:

| Noise | Generation | Sounds like |
|-------|-----------|-------------|
| White | `randn()` samples | Radio static, hiss |
| Pink | `FFT → 1/√f → IFFT` | Wind, crowd, natural ambience |
| Brown | `FFT → 1/f → IFFT` | Thunder, engines, structural rumble |

### Path Portability

All JSONL paths are **relative to project root** (`labeled_by_keyword/shoot/file.wav`), so the same files work on your local machine and in Colab.

### Disk Space

| Mode | Space | When to use |
|------|-------|-------------|
| Full WAVs | ~8 GB | Offline fine-tuning |
| `--skip-aug-write` | ~10 MB | Tight disk; Colab generates noise on-the-fly |
| Clean-only | ~10 MB | Quick baseline experiments |

---

## Related Work

This project is part of a larger **EasyLife** emergency response system. The companion **WETL (Whisper Embedding Transfer Learning)** classifier achieves >99.9% confidence on 3-way emergency categorization (Medical/Fire/Police) with a 97 KB model — proving that Whisper's frozen embeddings carry rich semantic information even without fine-tuning.

While WETL answers *"what type of emergency?"*, this STT pipeline answers *"what exactly did they say?"* — both are needed for a complete emergency response system.

---

## License

Capstone research project — educational and academic purposes.
