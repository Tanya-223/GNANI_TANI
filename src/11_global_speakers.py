#!/usr/bin/env python3
"""
Link speakers across recordings, not just within one call.

Diarization only numbers speakers inside a single recording, so "speaker 0" in
two different files has nothing to do with each other. Here I give each local
speaker one mean ECAPA embedding (over its 3 longest segments), cluster all of
them together by cosine distance, and hand out a global id. There's no ground
truth for who-is-who across calls, so I report a threshold sweep, pick a
conservative point, and write speaker_id_global back into the dataset files.

Run: python src/11_global_speakers.py [threshold]
"""
import os, sys, json, collections, csv
import numpy as np, soundfile as sf, torch
from sklearn.cluster import AgglomerativeClustering
from speechbrain.inference.speaker import EncoderClassifier

SR = 16000
CHOSEN = float(sys.argv[1]) if len(sys.argv) > 1 else 0.6   # cosine dist for cross-rec identity
M = "output/manifests"; DS = "output/dataset"

def main():
    segs = [json.loads(l) for l in open(f"{M}/02_segments.jsonl")]
    by_spk = collections.defaultdict(list)
    for s in segs:
        by_spk[s["speaker_id_local"]].append(s)
    local_ids = sorted(by_spk)
    print(f"local speakers: {len(local_ids)} across {len(set(s['recording_id'] for s in segs))} recordings")

    model = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                           savedir="data/work/.ecapa", run_opts={"device": "cpu"})
    def embed(path):
        x, _ = sf.read(path, dtype="float32", always_2d=False)
        if x.ndim > 1: x = x.mean(1)
        t = torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0)
        with torch.no_grad(): e = model.encode_batch(t).squeeze().cpu().numpy()
        return e/(np.linalg.norm(e)+1e-9)

    # mean embedding per local speaker (up to 3 longest segments)
    vecs = []
    for sid in local_ids:
        picks = sorted(by_spk[sid], key=lambda s: -s["duration_sec"])[:3]
        es = [embed(p["segment_file"]) for p in picks]
        v = np.mean(es, axis=0); vecs.append(v/(np.linalg.norm(v)+1e-9))
    X = np.vstack(vecs)

    # threshold sweep
    print("\ncross-recording clustering sweep:")
    sweep = []
    for th in [0.4, 0.5, 0.6, 0.7, 0.8]:
        cl = AgglomerativeClustering(n_clusters=None, metric="cosine",
                                     linkage="average", distance_threshold=th).fit_predict(X)
        ng = len(set(cl))
        # global speakers spanning >1 recording
        g2rec = collections.defaultdict(set)
        for sid, g in zip(local_ids, cl):
            g2rec[g].add(sid.rsplit("_spk", 1)[0])
        multi = sum(1 for r in g2rec.values() if len(r) > 1)
        sweep.append((th, ng, multi))
        print(f"  th={th}: {ng} global speakers, {multi} span >1 recording")

    # chosen clustering
    labels = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                     distance_threshold=CHOSEN).fit_predict(X)
    local2global = {sid: f"G{int(g):03d}" for sid, g in zip(local_ids, labels)}
    g2rec = collections.defaultdict(set)
    for sid, g in local2global.items():
        g2rec[g].add(sid.rsplit("_spk", 1)[0])
    n_global = len(set(local2global.values()))
    cross = sum(1 for r in g2rec.values() if len(r) > 1)
    print(f"\nCHOSEN th={CHOSEN}: {len(local_ids)} local -> {n_global} global speakers; "
          f"{cross} appear in >1 recording")

    # write map
    with open(f"{M}/11_global_speakers.jsonl", "w") as fh:
        for sid, g in local2global.items():
            fh.write(json.dumps({"speaker_id_local": sid, "speaker_id_global": g,
                                 "n_recordings": len(g2rec[g])}) + "\n")

    # patch dataset jsonl files + csv
    for name in ["dataset", "accept", "review", "reject"]:
        p = f"{DS}/{name}.jsonl"
        if not os.path.exists(p): continue
        rows = [json.loads(l) for l in open(p)]
        for r in rows:
            r["speaker_id_global"] = local2global.get(r.get("speaker_id_local"))
        with open(p, "w") as fh:
            for r in rows: fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    # csv: rebuild with new column
    pc = f"{DS}/metadata.csv"
    if os.path.exists(pc):
        rows = list(csv.DictReader(open(pc)))
        for r in rows:
            r["speaker_id_global"] = local2global.get(r.get("speaker_id_local"), "")
        cols = list(rows[0].keys())
        with open(pc, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)

    # write the appendix out for the PDF build to pick up
    sec = ["\n\n<div style='page-break-before:always'></div>\n",
           "# Appendix B — Global (cross-recording) speaker linking (executed)\n",
           f"Each local diarized speaker was embedded (mean ECAPA) and clustered across "
           f"all recordings to assign a global id.\n",
           f"- **{len(local_ids)} local speakers → {n_global} global speakers** (cosine threshold {CHOSEN})",
           f"- **{cross} global speakers appear in more than one recording** (cross-call matches)",
           "- threshold sweep (no ground truth, so the chosen point is a conservative verification operating point):\n",
           "  | cosine th | global speakers | span >1 recording |", "  |---|---|---|"]
    for th, ng, mu in sweep:
        sec.append(f"  | {th} | {ng} | {mu} |")
    sec.append(f"\n`speaker_id_global` added to every record in `output/dataset/` + `metadata.csv`.\n")
    text = "\n".join(sec)
    os.makedirs("output/analysis", exist_ok=True)
    with open("output/analysis/global_speakers.md", "w") as fh: fh.write(text)
    print(text)

if __name__ == "__main__":
    main()
