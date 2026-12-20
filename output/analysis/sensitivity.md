

<div style='page-break-before:always'></div>

# Appendix A — Threshold Sensitivity Analysis (executed)

**A. Accept-cutoff sweep** (quality-score cutoff; precision/recall vs LLM-judge, labelled n=147)

| cutoff | #accepted (all) | accept % | precision | recall | F1 |
|---|---|---|---|---|---|
| 0.5 | 2095 | 97.9% | 0.941 | 0.934 | 0.937 |
| 0.6 | 2095 | 97.9% | 0.941 | 0.934 | 0.937 |
| 0.7 | 2095 | 97.9% | 0.941 | 0.934 | 0.937 |
| 0.8 | 2069 | 96.7% | 0.941 | 0.934 | 0.937 |
| 0.9 | 2066 | 96.6% | 0.940 | 0.926 | 0.933 |
| 1.0 | 1999 | 93.5% | 0.969 | 0.926 | 0.947 |

_Chosen operating point (~0.8) keeps high precision vs the judge while retaining most data._

**B. TTA stability-cutoff sweep** (self-CER cutoff, n=266 probed)

| CER cutoff | #stable | stable % |
|---|---|---|
| ≤0.10 | 80 | 30.1% |
| ≤0.15 | 131 | 49.2% |
| ≤0.20 | 171 | 64.3% |
| ≤0.25 | 190 | 71.4% |
| ≤0.30 | 202 | 75.9% |
| ≤0.40 | 230 | 86.5% |
| ≤0.50 | 242 | 91.0% |

**C. Diarization clustering-threshold sweep** (detected #speakers vs cosine threshold)

| recording | th=0.6 | th=0.7 | th=0.8 | th=0.9 | th=1.0 | th=1.1 | th=1.2 |
|---|---|---|---|---|---|---|---|
| audio_022 | 221 | 93 | 24 | 4 | 1 | 1 | 1 |
| audio_077 | 137 | 55 | 13 | 4 | 1 | 1 | 1 |
| audio_010 | 216 | 80 | 22 | 3 | 1 | 1 | 1 |
| audio_038 | 103 | 37 | 10 | 3 | 1 | 1 | 1 |

_The chosen threshold **0.9** gives stable, plausible speaker counts; lower values over-split, higher values collapse speakers._
