# Multilingual ASR Dataset Curation — Full Metrics Report

_All values computed from executed pipeline manifests. Reference-free (unlabelled source); stability/calibration metrics stand in for accuracy._

![Pipeline architecture](../docs/architecture.svg)

## Stage 0 — Ingest & normalize
- recordings: **82** | total audio: **5.51 h** | resample success: 82/82 (100%)
- sample rates: {44100: 6, 16000: 61, 48000: 15} → needed resample: 21 (25.6%)
- channels: {1: 77, 2: 5} → needed downmix: 5
- per-file duration (s): p10=1.31 p50=9.32 p90=910.0

## Stage 1 — Segmentation & diarization
- VAD speech retained: **4.78 h / 5.51 h = 86.8%** | silence removed: 0.73 h | spans: 2158
- per-recording speech ratio: p10=0.73 p50=0.89 p90=0.99
- **utterances: 2141** (4.81 h) | duration (s): p10=1.5 p50=5.5 p90=20.0 | within 1–20 s: 100.0%
- utterances/recording: p10=1 p50=1 p90=124 | recordings with segments: 78/82
- speakers/recording: {1: 61, 2: 11, 3: 4, 4: 2}
- _DER/JER not computable (no reference diarization on unlabelled audio)._

## Stage 2 — Language identification (Gnani Prisma, indic-auto)
- languages detected: **10** | distribution: kn-IN:495, ta-IN:414, bn-IN:398, gu-IN:397, hi-IN:380, pa-IN:11, mr-IN:6, te-IN:6, en-IN:2, ml-IN:2
- **LID coverage on short turns (<2 s): 93.9%** (321/342) vs long (≥2 s): 99.6%
- per-recording language purity (dominant lang share): p10=0.96 p50=1.0 p90=1.0 median
- recordings with >1 detected language (code-switch / LID variation): 16/78

## Stage 3 — Transcription (Gnani Prisma v3.0)
- transcribed: **2139** | errors: 2 | empty (silence): 28 (1.3%)
- total words: **38,627** | total characters: 230,861
- words/segment: p10=3 p50=12 p90=41 | chars/segment: p10=20 p50=78 p90=259
- Prisma processing_time (s): p10=0.16 p50=0.32 p90=0.54

## Stage 4 — Reference-free quality signals
- SNR (dB): p10=21.7 p50=37.68 p90=63.07 | char-rate (chars/s): p10=9.09 p50=13.6 p90=18.29 | script-consistency: p10=1.0 p50=1.0 p90=1.0
- **TTA self-consistency**: 266 uncertain segments probed | self-CER: p10=0.05 p50=0.15 p90=0.46 | stable (CER≤0.25): 71.4%
- TTA median CER by perturbation: noise20db=0.040, tempo+6=0.188, tempo-6=0.173
- LLM-judge calibration sample: n=185 | fluency(1–5): p10=3 p50=5 p90=5 | verdicts: {'accept': 136, 'reject': 11, 'review': 35, None: 3}

## Stage 5 — Anomaly / hallucination detection
- clean (0 flags): **2060 (96.3%)** | flagged (≥1): 79 (3.7%)
    - judge_incomplete: 61 (2.9%)
    - too_sparse: 39 (1.8%)
    - empty: 28 (1.3%)
    - judge_hallucination: 4 (0.2%)
    - repetition_loop: 4 (0.2%)
    - low_snr: 2 (0.1%)
    - script_mismatch: 1 (0.0%)

## Stage 6 — Arbitration & tiering
- **accept**: 1988 (92.9%)
- **review**: 100 (4.7%)
- **reject**: 51 (2.4%)
- human-review workload: 100 segments ≈ 9.0 min of audio
- **calibration (cheap signals vs LLM-judge, stratified n=147, 136 accept / 11 reject): AUC = 0.769, Cohen's κ = 0.198**
  | language | n | AUC | κ |
  |---|---|---|---|
  | kn-IN | 26 | 0.800 | 0.000 |
  | ta-IN | 28 | 0.712 | 0.462 |
  | bn-IN | 47 | 0.478 | -0.029 |
  | gu-IN | 22 | – | – (one class) |
  | hi-IN | 24 | 0.952 | 0.500 |
  _Honest note: data is overwhelmingly clean (few true rejects), so κ is imbalance-sensitive; the signals are a fair—not perfect—proxy, weakest on Bengali._

## Stage 7 — Final dataset
- total 2141 | **accept 1988 (92.9%, 4.59 h)** | review 100 | reject 51
- unique speakers in accept set: 85 | median accepted duration: 5.9 s
- **accept rate & hours by language:**
  | lang | accepted | accept rate | hours |
  |---|---|---|---|
  | kn-IN | 482/495 | 97.4% | 1.67 |
  | ta-IN | 398/414 | 96.1% | 0.57 |
  | bn-IN | 368/398 | 92.5% | 0.71 |
  | gu-IN | 363/397 | 91.4% | 0.69 |
  | hi-IN | 357/380 | 93.9% | 0.95 |
  | pa-IN | 8/11 | 72.7% | 0.00 |
  | mr-IN | 5/6 | 83.3% | 0.00 |
  | te-IN | 5/6 | 83.3% | 0.00 |
  | en-IN | 2/2 | 100.0% | 0.00 |
  | ml-IN | 0/2 | 0.0% | 0.00 |

## True WER/CER
- _No gold references supplied. Add `output/manifests/gold.jsonl` ({segment_id, reference}) to compute true WER/CER on a verified subset._