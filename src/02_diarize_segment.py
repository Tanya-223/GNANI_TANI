#!/usr/bin/env python3
"""
Stage 1b: work out who's speaking when, and cut the audio into utterances.

Starting from the VAD spans, I window each span and embed the windows with
SpeechBrain ECAPA, then cluster those embeddings (agglomerative, cosine) to get
per-recording speaker labels. Neighbouring windows from the same speaker get
merged back into turns, and I slice the turns into 1-20s utterances, breaking on
the VAD gaps. Each utterance is written out as its own single-channel wav plus a
row in the segment manifest.

All the audio I/O goes through soundfile because torchaudio broke on torch 2.16.

Run: python src/02_diarize_segment.py <vad.jsonl> <seg_dir> <seg_manifest.jsonl> [limit]
"""
import sys, os, json
import numpy as np
import soundfile as sf
import torch
from sklearn.cluster import AgglomerativeClustering
from speechbrain.inference.speaker import EncoderClassifier

SR = 16000
WIN = 1.5          # embedding window (s)
HOP = 0.75         # window hop (s)
MIN_UTT = 1.0
MAX_UTT = 20.0
GAP_SPLIT = 0.5    # split a turn where VAD gap exceeds this (s)
CLUSTER_THRESH = 0.9   # cosine distance; tuned on telephony (0.72 over-split, 1.0 collapsed)

_model = None
def get_model():
    global _model
    if _model is None:
        _model = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir="data/work/.ecapa",
            run_opts={"device": "cpu"})
    return _model

def load_wav(path):
    data, sr = sf.read(path, dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    assert sr == SR
    return data

def embed(model, chunk):
    t = torch.from_numpy(np.ascontiguousarray(chunk)).unsqueeze(0)
    with torch.no_grad():
        e = model.encode_batch(t).squeeze().cpu().numpy()
    return e / (np.linalg.norm(e) + 1e-9)

def cluster_windows(embs):
    if len(embs) == 1:
        return np.array([0])
    X = np.vstack(embs)
    cl = AgglomerativeClustering(n_clusters=None, metric="cosine",
                                 linkage="average",
                                 distance_threshold=CLUSTER_THRESH)
    return cl.fit_predict(X)

def main():
    vad_path, seg_dir, seg_manifest = sys.argv[1], sys.argv[2], sys.argv[3]
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
    os.makedirs(seg_dir, exist_ok=True)
    os.makedirs(os.path.dirname(seg_manifest), exist_ok=True)
    recs = [json.loads(l) for l in open(vad_path)]
    if limit:
        recs = recs[:limit]
    model = get_model()
    all_segs = []
    for ri, r in enumerate(recs, 1):
        rid = r["recording_id"]
        audio = load_wav(r["normalized_file"])
        # 1) collect windows across all speech spans
        wins = []  # (start, end)
        for sp in r["spans"]:
            s, e = sp["start"], sp["end"]
            t = s
            while t < e:
                w_end = min(t + WIN, e)
                if w_end - t >= 0.4:
                    wins.append((t, w_end))
                t += HOP
        if not wins:
            continue
        # 2) embed
        embs = [embed(model, audio[int(s*SR):int(e*SR)]) for (s, e) in wins]
        # 3) cluster -> speaker per window
        labels = cluster_windows(embs)
        n_spk = len(set(labels))
        # 4) build frame->speaker, merge into turns
        turns = []  # (start, end, spk)
        cs, ce, csp = wins[0][0], wins[0][1], labels[0]
        for (s, e), lab in zip(wins[1:], labels[1:]):
            if lab == csp and s - ce <= GAP_SPLIT:
                ce = e
            else:
                turns.append((cs, ce, int(csp)))
                cs, ce, csp = s, e, lab
        turns.append((cs, ce, int(csp)))
        # 5) cut turns into utterances (cap at MAX_UTT, drop < MIN_UTT)
        uidx = 0
        for (s, e, spk) in turns:
            t = s
            while t < e:
                u_end = min(t + MAX_UTT, e)
                if u_end - t >= MIN_UTT:
                    seg_id = f"{rid}_spk{spk}_{uidx:04d}"
                    out_wav = os.path.join(seg_dir, seg_id + ".wav")
                    clip = audio[int(t*SR):int(u_end*SR)]
                    sf.write(out_wav, clip, SR, subtype="PCM_16")
                    all_segs.append({
                        "segment_id": seg_id,
                        "recording_id": rid,
                        "segment_file": os.path.relpath(out_wav),
                        "start_sec": round(t, 3),
                        "end_sec": round(u_end, 3),
                        "duration_sec": round(u_end - t, 3),
                        "sample_rate": SR,
                        "channels": 1,
                        "speaker_id_local": f"{rid}_spk{spk}",
                        "n_speakers_in_recording": n_spk,
                    })
                    uidx += 1
                t = u_end
        if ri % 5 == 0 or limit:
            print(f"  {ri}/{len(recs)} {rid}: {n_spk} speakers, "
                  f"{len(turns)} turns, {uidx} utterances")
    with open(seg_manifest, "w") as fh:
        for s in all_segs:
            fh.write(json.dumps(s) + "\n")
    durs = [s["duration_sec"] for s in all_segs]
    print(f"\nTOTAL: {len(all_segs)} utterances from {len(recs)} recordings")
    if durs:
        print(f"utterance dur min/median/max: "
              f"{min(durs):.1f}/{sorted(durs)[len(durs)//2]:.1f}/{max(durs):.1f} s")
        print(f"total segmented audio: {sum(durs)/3600:.2f} h")
    print(f"manifest: {seg_manifest}")

if __name__ == "__main__":
    main()
