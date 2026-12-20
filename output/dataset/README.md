# Dataset — multilingual ASR training set (curated)

This folder is the deliverable: the validated, speaker-wise transcripts produced
by the pipeline in this repo, with the audio in `../segments/`.

## Files

| file | what's in it |
|---|---|
| `dataset.jsonl` | every segment (2,141), one JSON object per line, with its tier |
| `accept.jsonl` | the training-ready subset (1,988 segments, ~4.59 h) |
| `train.jsonl` / `val.jsonl` | speaker-disjoint 85/15 split of the accept set, in trainer format |
| `review.jsonl` | 100 segments the pipeline wasn't sure about, ranked worst-first for a human |
| `reject.jsonl` | 51 segments to drop (empty / hallucinated / unusable) |
| `metadata.csv` | the same records flattened into one spreadsheet |
| `../segments/*.wav` | the single-channel speaker-wise audio, 16 kHz mono 16-bit |

Audio paths in `audio_file` are relative to the project root, so keep the
`output/` folder structure if you move the dataset.

## Training split (`train.jsonl` / `val.jsonl`)

These are the accept set split for an ASR trainer, in the field names NeMo /
ESPnet / HF expect: `audio_filepath`, `text`, `duration` (plus `language` and
`speaker_id`). The split is **speaker-disjoint** — no speaker appears in both
halves (keyed on the cross-recording global id), so the validation score isn't
inflated by hearing the same voice during training. Both halves cover all the
main languages. Train keeps the dominant voices and most of the audio (~3.9 h);
val is a held-out ~0.7 h. Regenerate with `python src/13_split.py`.

## Record schema

Each row carries the audio, the label, the language, who spoke, how much I trust
it, and enough provenance to reproduce it.

**Audio & segmentation**
- `segment_id` — unique id, `<recording>_<localspeaker>_<index>`
- `audio_file` — path to the utterance wav
- `recording_id` — which original recording it came from
- `start_sec`, `end_sec`, `duration_sec` — where in the recording, and how long
- `sample_rate` (16000), `channels` (1)

**Label & language**
- `transcript` — the Gnani Prisma transcript, in native script
- `language` — detected language code (e.g. `kn-IN`, `hi-IN`)

**Speaker**
- `speaker_id_local` — speaker within this recording
- `speaker_id_global` — same person linked across recordings (e.g. `G022`)
- `n_speakers_in_recording`

**Quality & validation**
- `quality_tier` — `accept` / `review` / `reject`
- `human_review_flag` — true if it's in the review queue
- `rule_score` — 0–1 confidence from the free local signals
- `judge_verdict`, `judge_fluency`, `judge_complete`, `judge_hallucination` — LLM-judge, where it ran
- `tta_mean_cer` — self-consistency drift under audio perturbation (lower = more stable)
- `anomaly_flags` — `;`-separated flags (empty, too_sparse, repetition_loop, script_mismatch, low_snr, …)
- `est_snr_db`, `char_rate`, `script_consistency` — the raw signals behind the score

**Provenance (for reproducibility)**
- `asr_model`, `model_versions` — exactly which models produced this row
- `pipeline_config_hash` — hash of `config/pipeline.yaml` the run used
- `processed_at` — timestamp

## How to use it

For training, take `accept.jsonl` (or `metadata.csv` filtered to
`quality_tier == accept`). Send `review.jsonl` to a human before using it. Drop
`reject.jsonl`.

## Honest caveats

- The source audio is unlabelled, so there's **no true WER** — `rule_score` and
  `tta_mean_cer` are confidence proxies, not accuracy.
- The signal-vs-judge calibration is strongest on Hindi/Kannada and weakest on
  Bengali (see the report). Treat Bengali `accept` rows with a little more caution.
- Diarization is a non-gated ECAPA baseline; it's reliable on the 1–2 speaker
  calls that dominate this sample.
