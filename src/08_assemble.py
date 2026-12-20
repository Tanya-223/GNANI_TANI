#!/usr/bin/env python3
"""
Stage 7: stitch everything together into the actual deliverable.

This joins all the per-segment manifests into one record each: the speaker-wise
audio path, the validated transcript and language, the full metadata, the quality
tier and review flag, and the config hash so a run stays reproducible.

It writes the canonical dataset.jsonl (everything, with tiers), then splits off
accept.jsonl (training-ready), review.jsonl (the ranked human queue) and
reject.jsonl, plus a flat metadata.csv for anyone who'd rather open a spreadsheet.

Run: python src/08_assemble.py
"""
import os, json, hashlib, datetime, csv

ROOT = "."
M = "output/manifests"
OUT = "output/dataset"

def load(path):
    return {json.loads(l)["segment_id"]: json.loads(l)
            for l in open(path)} if os.path.exists(path) else {}

def config_hash():
    p = "config/pipeline.yaml"
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16] if os.path.exists(p) else "na"

def main():
    os.makedirs(OUT, exist_ok=True)
    segs = load(f"{M}/02_segments.jsonl")
    gn = load(f"{M}/04_gnani.jsonl")
    dec = load(f"{M}/07_decisions.jsonl")
    gpath = f"{M}/11_global_speakers.jsonl"
    gmap = {}
    if os.path.exists(gpath):
        for l in open(gpath):
            r = json.loads(l)
            gmap[r["speaker_id_local"]] = r["speaker_id_global"]
    chash = config_hash()
    now = datetime.datetime.now().isoformat(timespec="seconds")
    models = {"asr_primary": "gnani-prisma-v3.0", "lid": "gnani-prisma-v3.0",
              "vad": "silero-v6", "diarizer": "speechbrain-ecapa+agglomerative",
              "llm_judge": "gemini-3.5-flash-lite"}

    records = []
    for sid, s in segs.items():
        g = gn.get(sid, {}); d = dec.get(sid, {})
        j = d.get("judge", {})
        rec = {
            "segment_id": sid,
            "audio_file": s.get("segment_file"),
            "recording_id": s.get("recording_id"),
            "start_sec": s.get("start_sec"), "end_sec": s.get("end_sec"),
            "duration_sec": s.get("duration_sec"),
            "sample_rate": s.get("sample_rate"), "channels": s.get("channels"),
            "speaker_id_local": s.get("speaker_id_local"),
            "speaker_id_global": gmap.get(s.get("speaker_id_local")),
            "n_speakers_in_recording": s.get("n_speakers_in_recording"),
            "language": g.get("gnani_language"),
            "transcript": g.get("gnani_transcript", ""),
            # quality & validation
            "quality_tier": d.get("quality_tier", "review" if sid in dec else "unscored"),
            "human_review_flag": d.get("human_review_flag"),
            "rule_score": d.get("rule_score"),
            "judge_verdict": j.get("verdict"), "judge_fluency": j.get("fluency"),
            "judge_complete": j.get("complete"), "judge_hallucination": j.get("hallucination"),
            "tta_mean_cer": d.get("tta_mean_cer"),
            "anomaly_flags": d.get("anomaly_flags", []),
            "disagreement": d.get("disagreement"),
            "est_snr_db": d.get("est_snr_db"), "char_rate": d.get("char_rate"),
            "script_consistency": d.get("script_consistency"),
            # provenance / reproducibility
            "asr_model": g.get("gnani_model"),
            "model_versions": models,
            "pipeline_config_hash": chash,
            "processed_at": now,
        }
        records.append(rec)

    # canonical + partitions
    with open(f"{OUT}/dataset.jsonl", "w") as fh:
        for r in records: fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    accept = [r for r in records if r["quality_tier"] == "accept"]
    review = sorted([r for r in records if r["quality_tier"] == "review"],
                    key=lambda r: -(r.get("disagreement") or 0))
    reject = [r for r in records if r["quality_tier"] == "reject"]
    for name, rs in [("accept", accept), ("review", review), ("reject", reject)]:
        with open(f"{OUT}/{name}.jsonl", "w") as fh:
            for r in rs: fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # flat CSV, so a reviewer can just open it in a spreadsheet and see everything
    cols = ["segment_id","audio_file","recording_id","start_sec","end_sec","duration_sec",
            "sample_rate","channels","language","transcript",
            "speaker_id_local","speaker_id_global","n_speakers_in_recording",
            "quality_tier","human_review_flag","rule_score","judge_verdict","judge_fluency",
            "judge_complete","judge_hallucination","tta_mean_cer","anomaly_flags",
            "est_snr_db","char_rate","script_consistency","pipeline_config_hash"]
    with open(f"{OUT}/metadata.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in records:
            flat = {**r, "anomaly_flags": ";".join(r.get("anomaly_flags") or [])}
            w.writerow(flat)

    acc_h = sum(r["duration_sec"] or 0 for r in accept)/3600
    tot_h = sum(r["duration_sec"] or 0 for r in records)/3600
    print(f"=== STAGE 7 — FINAL DATASET ===")
    print(f"  total segments: {len(records)} ({tot_h:.2f} h)")
    print(f"  accept (training-ready): {len(accept)} ({acc_h:.2f} h)")
    print(f"  review (human queue):    {len(review)}")
    print(f"  reject:                  {len(reject)}")
    print(f"  config hash: {chash}")
    print(f"  written -> {OUT}/ (dataset.jsonl, accept/review/reject.jsonl, metadata.csv)")

if __name__ == "__main__":
    main()
