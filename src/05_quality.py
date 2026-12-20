#!/usr/bin/env python3
"""
Stages 4 and 5: score each transcript with no reference to lean on, and flag the
obviously-broken ones. Gnani-only.

The signals here are all things I can get for free from the audio and the text.
On the acoustic side, SNR and RMS. On the text side, char/word counts and
speaking rate, a word-repeat ratio to catch hallucination loops, and a
script-consistency check (how many letters actually belong to the detected
language's script). On top of those I ask the Gemini LLM-judge for fluency,
completeness and a hallucination call, which is the one signal that holds up
across Indic scripts where plain string matching tells you nothing.

Writes output/manifests/05_quality.jsonl with the anomaly flags attached.

Run: python src/05_quality.py <segments.jsonl> <gnani.jsonl> <out.jsonl> [limit] [judge_workers]
"""
import sys, os, json, math, collections, unicodedata
import numpy as np, soundfile as sf
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, os.path.dirname(__file__))
from llm_judge import LLMJudge

SR = 16000
# which Unicode block each language's letters should mostly fall in
SCRIPT = {"hi-IN":"DEVANAGARI","mr-IN":"DEVANAGARI","bn-IN":"BENGALI","as-IN":"BENGALI",
          "gu-IN":"GUJARATI","pa-IN":"GURMUKHI","kn-IN":"KANNADA","ml-IN":"MALAYALAM",
          "ta-IN":"TAMIL","te-IN":"TELUGU","en-IN":"LATIN"}

def est_snr_db(x):
    """Rough SNR with no noise profile: treat the loud frames (p90) as speech and
    the quiet ones (p10) as noise floor, and take the ratio in dB."""
    if len(x) < SR//10: return None
    frame = 400  # 25 ms
    e = np.array([np.sqrt(np.mean(x[i:i+frame]**2)+1e-12)
                  for i in range(0, len(x)-frame, frame)])
    if len(e) < 4: return None
    noise = np.percentile(e, 10); sig = np.percentile(e, 90)
    if noise <= 0: return None
    return round(20*math.log10((sig+1e-9)/(noise+1e-9)), 2)

def script_consistency(text, lang):
    want = SCRIPT.get(lang)
    letters = [c for c in text if c.isalpha()]
    if not letters or not want: return None
    good = 0
    for c in letters:
        try: name = unicodedata.name(c)
        except ValueError: continue
        if name.startswith(want): good += 1
    return round(good/len(letters), 3)

def max_word_repeat_ratio(text):
    w = text.split()
    if len(w) < 3: return 0.0
    c = collections.Counter(w)
    return round(c.most_common(1)[0][1]/len(w), 3)

def anomaly_flags(sig):
    flags = []
    if not sig.get("gnani_transcript"): flags.append("empty")
    if sig.get("char_rate") is not None and sig["char_rate"] < 1.5: flags.append("too_sparse")
    if sig.get("max_word_repeat_ratio", 0) > 0.5: flags.append("repetition_loop")
    if sig.get("script_consistency") is not None and sig["script_consistency"] < 0.6:
        flags.append("script_mismatch")
    if sig.get("est_snr_db") is not None and sig["est_snr_db"] < 8: flags.append("low_snr")
    j = sig.get("judge", {})
    if j.get("hallucination"): flags.append("judge_hallucination")
    if j.get("complete") is False: flags.append("judge_incomplete")
    return flags

def main():
    seg_f, gnani_f, out_f = sys.argv[1], sys.argv[2], sys.argv[3]
    limit = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4].strip() else None
    jworkers = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    segs = {json.loads(l)["segment_id"]: json.loads(l) for l in open(seg_f)}
    gn = {json.loads(l)["segment_id"]: json.loads(l) for l in open(gnani_f)}
    ids = [i for i in gn if "error" not in gn[i]]
    if limit: ids = ids[:limit]
    judge = LLMJudge()

    # pass 1: cheap signals
    base = {}
    for sid in ids:
        g = gn[sid]; s = segs.get(sid, {})
        txt = g.get("gnani_transcript", "") or ""
        dur = s.get("duration_sec") or 0.001
        try:
            x, _ = sf.read(s["segment_file"], dtype="float32", always_2d=False)
            if x.ndim > 1: x = x.mean(1)
        except Exception:
            x = np.zeros(1, dtype="float32")
        base[sid] = {
            "segment_id": sid, "recording_id": s.get("recording_id"),
            "duration_sec": s.get("duration_sec"),
            "gnani_transcript": txt, "gnani_language": g.get("gnani_language"),
            "char_count": len(txt), "word_count": len(txt.split()),
            "char_rate": round(len(txt)/dur, 2), "word_rate": round(len(txt.split())/dur, 2),
            "est_snr_db": est_snr_db(x), "rms": round(float(np.sqrt(np.mean(x**2)+1e-12)), 4),
            "max_word_repeat_ratio": max_word_repeat_ratio(txt),
            "script_consistency": script_consistency(txt, g.get("gnani_language")),
        }

    # pass 2: LLM-judge (parallel), reusing any prior OK verdicts so I can resume
    prior = {}
    if os.path.exists(out_f):
        for l in open(out_f):
            r = json.loads(l)
            if r.get("judge", {}).get("_ok"):
                prior[r["segment_id"]] = r["judge"]
    reused = 0
    for sid in ids:
        if sid in prior:
            base[sid]["judge"] = prior[sid]; reused += 1
    todo = [sid for sid in ids if sid not in prior]
    print(f"judge: reusing {reused} prior OK verdicts, judging {len(todo)}")

    def judge_one(sid):
        b = base[sid]
        return sid, judge.judge(b["gnani_transcript"], b["gnani_language"])
    done = 0
    with ThreadPoolExecutor(max_workers=jworkers) as ex:
        for fut in as_completed([ex.submit(judge_one, sid) for sid in todo]):
            sid, verdict = fut.result()
            base[sid]["judge"] = verdict
            done += 1
            if done % 50 == 0: print(f"  judged {done}/{len(todo)}")

    with open(out_f, "w") as fh:
        for sid in ids:
            b = base[sid]; b["anomaly_flags"] = anomaly_flags(b)
            fh.write(json.dumps(b, ensure_ascii=False) + "\n")
    print(f"quality signals written for {len(ids)} segments -> {out_f}")

if __name__ == "__main__":
    main()
