

<div style='page-break-before:always'></div>

# Appendix B — Global (cross-recording) speaker linking (executed)

Each local diarized speaker was embedded (mean ECAPA) and clustered across all recordings to assign a global id.

- **90 local speakers → 56 global speakers** (cosine threshold 0.6)
- **21 global speakers appear in more than one recording** (cross-call matches)
- threshold sweep (no ground truth — chosen point is a conservative verification operating point):

  | cosine th | global speakers | span >1 recording |
  |---|---|---|
  | 0.4 | 86 | 4 |
  | 0.5 | 74 | 14 |
  | 0.6 | 56 | 21 |
  | 0.7 | 38 | 20 |
  | 0.8 | 15 | 13 |

`speaker_id_global` added to every record in `output/dataset/` + `metadata.csv`.
