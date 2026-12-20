# Building a Scalable Multilingual ASR Dataset Curation Pipeline

**Author:** Tanya K
**Task:** Convert unlabelled conversational audio into a validated, speaker-wise,
multilingual supervised dataset for training ASR models.
**Sample processed:** 82 `.wav` files (5.51 h) · **Hardware:** MacBook Air M4, 16 GB.

> Every number in this report comes from an **actual executed run** on the sample
> dataset (outputs in `output/`), not from estimates.

---

## 1. Overview — what I built

I built an end-to-end pipeline that takes raw, unlabelled conversational audio and
produces a clean, multilingual ASR training dataset. I used **Gnani's own Prisma model**
as the primary speech-to-text and language-ID engine, and added a **reference-free
validation layer** around it so that the transcripts can be trusted for training even
though the source audio has no ground-truth labels.

The pipeline runs in 7 stages (full architecture below):

![Pipeline architecture](docs/architecture.svg)

---

## 2. What I did — step by step

**Stage 0 — Ingest & normalize.** I resampled all 82 files to 16 kHz mono 16-bit using
ffmpeg (it even recovered one corrupted WAVE_EXTENSIBLE file). The input was mixed: 61
files at 16 kHz, 15 at 48 kHz, 6 at 44.1 kHz; 77 mono and 5 stereo (I downmixed those).

**Stage 1 — Segmentation & diarization.** I used Silero VAD to remove silence, then
SpeechBrain ECAPA speaker embeddings with agglomerative clustering to find who spoke
when, and cut each speaker turn into 1–20 s utterances. I tuned the clustering threshold
to 0.9 (0.72 wrongly split one call into 18 speakers; 1.0 collapsed everyone into 1).

**Stage 2 & 3 — Language ID + transcription.** I sent each utterance to **Gnani Prisma**
with `language_code=indic-auto`, which returns both the transcript and the detected
language in one call. I had to call it serially with rate-limit back-off (the API blocks
bursts), and made it resumable.

**Stage 4 — Quality estimation (reference-free).** For every segment I computed cheap,
local signals — SNR, speaking rate (chars/sec), script-consistency, word-repetition. On
top of that I added my two main ideas: **TTA self-consistency** (re-transcribe perturbed
audio and measure drift) and an **LLM-judge** (Gemini rates fluency / completeness /
hallucination in the native script).

**Stage 5 — Anomaly detection.** I flagged empty transcripts, repetition loops,
too-sparse text, script mismatches, low SNR, and judge-detected hallucinations.

**Stage 6 — Arbitration.** I fused the signals into one quality score and sorted every
segment into **accept / review / reject**. Where signals disagree, the segment goes to a
human-review queue ranked by a disagreement score. I treat "incomplete" (a sentence cut
by segmentation) as a non-blocking flag, not an error, because the text still matches its
cut audio.

**Stage 7 — Assembly.** I joined everything into the final dataset with full metadata and
a config hash for reproducibility.

---

## 3. Tools I used

| Role | Tool |
|---|---|
| Audio normalize / resample | ffmpeg |
| Voice activity detection | Silero VAD (ONNX) |
| Speaker diarization | SpeechBrain ECAPA + agglomerative clustering |
| **Primary ASR + language ID** | **Gnani Prisma v3.0** (`api.vachana.ai/stt/v3`) |
| TTA perturbation / DSP | librosa, numpy, soundfile |
| LLM-judge (calibration) | Gemini 3.5 Flash-Lite |
| Metrics | jiwer (CER), scikit-learn (AUC, Cohen's κ) |
| Language / compute | Python 3.13, PyTorch (Apple MPS), MacBook Air M4 |

---

## 4. Results & metrics (all from the real run)

**Input:** 82 recordings, 5.51 h.

**Stage 1 — segmentation**
- VAD speech: **4.78 h / 5.51 h (86.8 %)**, 2,158 spans
- **2,141 utterances**, 4.81 h, duration min/median/max = 1.0 / 5.5 / 20.0 s
- Speakers per recording: 1→61, 2→11, 3→4, 4→2 · 78/82 files produced segments

**Stage 2 & 3 — language ID + transcription** (2,139 transcribed, 2 errors, 28 empty)

| Language | n | % | Language | n | % |
|---|---|---|---|---|---|
| Kannada | 495 | 23.1% | Punjabi | 11 | 0.5% |
| Tamil | 414 | 19.4% | Marathi | 6 | 0.3% |
| Bengali | 398 | 18.6% | Telugu | 6 | 0.3% |
| Gujarati | 397 | 18.6% | English | 2 | 0.1% |
| Hindi | 380 | 17.8% | Malayalam | 2 | 0.1% |

→ a **5-language-balanced** Indic dataset.

**Stage 4 — quality**
- All segments: median SNR **37.7 dB**, median char-rate **13.6 chars/s**, median
  script-consistency **1.00**
- **TTA self-consistency** (266 uncertain segments probed): median self-CER **0.151**,
  **71.4 % stable** (CER ≤ 0.25)
- LLM-judge calibration sample (n = 185, stratified across 5 languages): 136 accept / 11 reject / 35 review, median fluency **5/5**

**Stage 5 — anomalies:** judge_incomplete 61, too_sparse 39, empty 28, judge_hallucination 4,
repetition_loop 4, low_snr 2, script_mismatch 1 (96.3 % of segments clean)

**Stage 6 — tiers & calibration**
- **accept 1,988 (92.9 %) · review 100 (4.7 %) · reject 51 (2.4 %)**
- Cheap signals vs LLM-judge: **AUC = 0.769**, **Cohen's κ = 0.198** (stratified, n=147:
  136 accept / 11 reject across 5 languages). Per-language AUC: hi 0.95, kn 0.80, ta 0.71,
  bn 0.48 (near-random — Bengali is the weakest), gu single-class.

**Stage 7 — final dataset**
- **2,141 total → 1,988 training-ready (4.59 h) · 100 review · 51 reject**
- Deliverables: `output/dataset/{dataset,accept,review,reject}.jsonl`, `metadata.csv`,
  the segment `.wav` files, and `output/REPORT.md`.

**Metadata kept per segment:** segment_id, audio path, recording_id, start/end/duration,
sample_rate, channels, speaker_id, language, transcript, quality_tier, human_review_flag,
quality score, judge verdict/fluency, tta_mean_cer, anomaly_flags, SNR, char_rate,
script_consistency, model versions, pipeline config hash, timestamp.

---

## 5. What I did differently from others

1. **I used Gnani's own Prisma model as the core engine**, not a generic open model. In my
   tests Whisper mislabelled Kannada as "English/foreign", whereas Prisma correctly
   detected the language and returned proper native script — so it is the right tool for
   Indian-language telephony audio.

2. **TTA self-consistency instead of a second ASR.** The usual trick is "run two models
   and check if they agree." I only have one good model, so instead I make Prisma
   *disagree with itself*: I perturb the audio (noise, ±6 % speed) and measure how much
   the transcript drifts. A stable transcript is trustworthy; a drifting one is flagged.
   This gives a consensus-style confidence signal from a single model.

3. **I calibrate cheap signals against an LLM-judge, then scale the cheap signals.** The
   free local signals predicted the LLM-judge's verdict with **AUC 0.769** (stratified over
   5 languages), so I tier the whole dataset with the fast/free signals instead of thousands
   of paid LLM calls — this is cheaper and does not depend on a rate-limited API.

4. **Code-switch / script awareness.** I check that each transcript's script matches its
   detected language, which catches wrong-language and mixed-script errors specific to
   Indian multilingual audio.

5. **An explicit disagreement-arbitration layer with active-learning review routing** —
   instead of a single confidence threshold, conflicting signals route a segment to a
   human-review queue ranked by how uncertain it is, so review effort goes where it helps.

---

## 6. Honest limitations

- **No true WER/CER** — the source audio is unlabelled, so accuracy cannot be measured
  directly. I report *stability* (TTA self-CER) and *calibration* instead. To get real WER,
  a native speaker can verify ~25 segments into `output/manifests/gold.jsonl` and the
  report script computes it.
- **The LLM-judge calibration is honest, not flattering.** Across a stratified n=147 sample
  (5 languages) the cheap signals reach **AUC 0.769 / κ 0.198**. The κ is low because the
  data is overwhelmingly clean (only ~11 true rejects), so a rare-event agreement metric is
  pessimistic. The signals work well on Hindi/Kannada (AUC 0.95/0.80) but are near-random on
  Bengali (AUC 0.48), which is the clearest place to improve. An earlier n=50 all-Kannada
  sample showed an inflated AUC 0.955 — I replaced it with this stratified measurement.
- **Diarization is a non-gated ECAPA baseline** — fine here (most files are 1–2 speakers);
  pyannote 3.1 (free HuggingFace token) would improve the multi-speaker files.

---

## 7. How to reproduce & scale

All stages are scripts in `src/` run in order (00→09); all models and thresholds live in
`config/pipeline.yaml`, whose hash is stamped into every segment. To scale to thousands of
hours: shard recordings across GPU workers for VAD/diarization, batch Prisma calls within
rate limits, and keep the TTA + LLM-judge bounded to the uncertain subset and a calibration
sample so cost grows sub-linearly.
