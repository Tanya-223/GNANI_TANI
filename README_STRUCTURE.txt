gnani/                      <- project root (CODE lives here)
├── src/                    <- pipeline code (scripts run from here)
├── config/                 <- pipeline config + model versions (hashed for reproducibility)
├── data/
│   ├── incoming/           <- PUT THE .zip HERE
│   ├── raw/                <- extracted .wav files (untrusted; never run code from here)
│   └── work/               <- resampled/intermediate audio
├── output/
│   ├── segments/           <- final single-channel speaker-wise utterances
│   └── manifests/          <- Lhotse/JSON manifests + metadata
├── notebooks/              <- metrics/plots
└── tests/
