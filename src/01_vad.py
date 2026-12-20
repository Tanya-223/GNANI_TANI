#!/usr/bin/env python3
"""
Stage 1a: figure out where the speech actually is (Silero VAD).

I pull out just the speech spans in each recording so the expensive Gnani calls
later only ever see real audio, never silence or line noise. One row per
recording goes to output/manifests/01_vad.jsonl. Runs fine on CPU.

Run: python src/01_vad.py <work_dir> <recordings_manifest.jsonl> <vad_out.jsonl>
"""
import sys, os, json
import numpy as np
import soundfile as sf
import torch
from silero_vad import load_silero_vad, get_speech_timestamps

SR = 16000

def read_audio_sf(path):
    """Read a file as mono 16k float32 with soundfile (torchaudio on 2.11 pulls in torchcodec, didn't want that)."""
    data, sr = sf.read(path, dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    assert sr == SR, f"expected {SR} Hz, got {sr}"
    return torch.from_numpy(np.ascontiguousarray(data))

def main():
    work_dir, rec_manifest, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    model = load_silero_vad(onnx=True)  # torch 2.16 killed torch.jit.load, so onnx it is
    recs = [json.loads(l) for l in open(rec_manifest)]
    results = []
    tot_speech = 0.0
    tot_audio = 0.0
    for i, r in enumerate(recs, 1):
        wav_path = r["normalized_file"]
        try:
            wav = read_audio_sf(wav_path)
        except Exception as e:
            print(f"  skip {r['recording_id']}: {e}")
            continue
        ts = get_speech_timestamps(wav, model, sampling_rate=SR,
                                   min_speech_duration_ms=250,
                                   min_silence_duration_ms=500,
                                   return_seconds=True)
        spans = [{"start": round(t["start"], 3), "end": round(t["end"], 3)} for t in ts]
        speech = sum(s["end"] - s["start"] for s in spans)
        dur = r["duration_sec"]
        tot_speech += speech; tot_audio += dur
        results.append({
            "recording_id": r["recording_id"],
            "normalized_file": wav_path,
            "duration_sec": dur,
            "n_speech_spans": len(spans),
            "speech_sec": round(speech, 2),
            "speech_ratio": round(speech / dur, 3) if dur else 0.0,
            "spans": spans,
        })
        if i % 10 == 0:
            print(f"  ...{i}/{len(recs)} recordings")
    with open(out_path, "w") as fh:
        for row in results:
            fh.write(json.dumps(row) + "\n")
    print(f"VAD done: {len(results)} recordings")
    if tot_audio > 0:
        print(f"total speech: {tot_speech/3600:.2f} h / {tot_audio/3600:.2f} h "
              f"({100*tot_speech/tot_audio:.1f}% speech)")
    print(f"total speech spans: {sum(r['n_speech_spans'] for r in results)}")
    print(f"manifest: {out_path}")

if __name__ == "__main__":
    main()
