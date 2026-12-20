#!/usr/bin/env python3
"""
Whisper transcription (mlx, Apple Silicon). NOTE: I ended up not using this.

My first plan was a two-model consensus: Gnani Prisma as the primary, Whisper as
an independent second opinion, and score each label by how well the two agreed.
Two things sank it. On this data mlx-whisper ran around 13s/segment (hours for
the whole set), and worse, it kept tagging Kannada as "English/foreign" and
mangling the native script, so its "agreement" would have been pure noise. I'm
keeping the script around for reproducibility, but the pipeline I actually ship
gets its consensus-style signal from my TTA self-consistency idea instead
(see 06_tta.py), using Gnani alone.

Run: python src/03_transcribe_whisper.py <segments.jsonl> <out.jsonl> [limit]
"""
import sys, os, json, time
import mlx_whisper

MODEL = "mlx-community/whisper-large-v3-turbo"

def main():
    seg_manifest, out_path = sys.argv[1], sys.argv[2]
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else None
    segs = [json.loads(l) for l in open(seg_manifest)]
    if limit:
        segs = segs[:limit]
    # resume support: skip already-done segment_ids
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(l)["segment_id"] for l in open(out_path)}
    mode = "a" if done else "w"
    t0 = time.time()
    n = 0
    with open(out_path, mode) as fh:
        for i, s in enumerate(segs, 1):
            if s["segment_id"] in done:
                continue
            try:
                r = mlx_whisper.transcribe(
                    s["segment_file"], path_or_hf_repo=MODEL,
                    word_timestamps=False, verbose=False)   # word ts too slow & unused
            except Exception as e:
                row = {"segment_id": s["segment_id"], "error": str(e)[:200]}
                fh.write(json.dumps(row) + "\n"); fh.flush(); continue
            segments = r.get("segments", [])
            # aggregate segment-level signals
            def avg(key):
                vals = [seg[key] for seg in segments if key in seg]
                return round(sum(vals)/len(vals), 4) if vals else None
            words = []
            for seg in segments:
                for w in seg.get("words", []):
                    words.append({"w": w.get("word", "").strip(),
                                  "s": round(w.get("start", 0), 3),
                                  "e": round(w.get("end", 0), 3),
                                  "p": round(w.get("probability", 0), 3)})
            row = {
                "segment_id": s["segment_id"],
                "whisper_text": r.get("text", "").strip(),
                "whisper_language": r.get("language"),
                "whisper_avg_logprob": avg("avg_logprob"),
                "whisper_no_speech_prob": avg("no_speech_prob"),
                "whisper_compression_ratio": avg("compression_ratio"),
                "whisper_words": words,
                "n_words": len(words),
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n"); fh.flush()
            n += 1
            if n % 25 == 0:
                rate = n / (time.time() - t0)
                print(f"  {n} transcribed ({rate:.1f}/s)")
    print(f"done: {n} new transcripts -> {out_path} ({time.time()-t0:.0f}s)")

if __name__ == "__main__":
    main()
