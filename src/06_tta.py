#!/usr/bin/env python3
"""
Stage 4, my self-consistency check (Gnani only).

I don't have a trustworthy second ASR, so instead I make Prisma disagree with
itself: take the segments I'm unsure about, nudge the audio a little,
re-transcribe, and see how far the text moves. Small drift (low CER) means the
transcript is solid; big drift means it's shaky and worth a flag.

The nudges are deliberately mild and realistic, a bit of added noise (~20 dB
SNR) and a +/-6% time-stretch with the pitch preserved. Only the uncertain
segments get this, and there's a hard call-cap so it can't run away with the
Gnani credits.

Run: python src/06_tta.py <quality.jsonl> <segments.jsonl> <out.jsonl> [max_calls]
"""
import sys, os, json, time, tempfile
import numpy as np, soundfile as sf, librosa
import jiwer
sys.path.insert(0, os.path.dirname(__file__))
from vachana_client import VachanaSTT

SR = 16000
RATE_DELAY = 0.9
BACKOFFS = [5, 10, 20]
DEFAULT_MAX_CALLS = 800

def is_html_block(b): return isinstance(b, dict) and "<!DOCTYPE html" in b.get("raw", "")

def perturb(x):
    rng = np.random.default_rng(0)
    # a bit of white noise, around 20 dB SNR
    p = np.mean(x**2) + 1e-12
    noise = rng.normal(0, np.sqrt(p/100.0), size=x.shape).astype("float32")
    v_noise = np.clip(x + noise, -1, 1)
    # same clip sped up and slowed down 6%, pitch left alone
    v_fast = librosa.effects.time_stretch(x, rate=1.06)
    v_slow = librosa.effects.time_stretch(x, rate=0.94)
    return {"noise20db": v_noise, "tempo+6": v_fast, "tempo-6": v_slow}

def is_uncertain(q):
    j = q.get("judge", {})
    if j.get("verdict") == "review": return True
    f = q.get("anomaly_flags", [])
    if any(x in f for x in ("script_mismatch", "low_snr", "too_sparse")): return True
    if j.get("fluency") in (2, 3): return True
    return False

def transcribe_robust(stt, path):
    for attempt in range(5):
        t = time.time()
        try:
            code, body = stt.transcribe(path)
        except Exception:
            time.sleep(RATE_DELAY); continue
        if code in (403, 429) and is_html_block(body):
            time.sleep(BACKOFFS[min(attempt, len(BACKOFFS)-1)]); continue
        if isinstance(body, dict) and body.get("success"):
            dt = time.time() - t
            if dt < RATE_DELAY: time.sleep(RATE_DELAY - dt)
            return body.get("transcript", "").strip()
        time.sleep(RATE_DELAY)
    return None

def cer(a, b):
    if not a and not b: return 0.0
    if not a or not b: return 1.0
    try: return round(float(jiwer.cer(a, b)), 4)
    except Exception: return None

def main():
    q_f, seg_f, out_f = sys.argv[1], sys.argv[2], sys.argv[3]
    max_calls = int(sys.argv[4]) if len(sys.argv) > 4 else DEFAULT_MAX_CALLS
    qual = [json.loads(l) for l in open(q_f)]
    segs = {json.loads(l)["segment_id"]: json.loads(l) for l in open(seg_f)}
    uncertain = [q for q in qual if is_uncertain(q) and q.get("gnani_transcript")]
    print(f"uncertain segments: {len(uncertain)} (of {len(qual)})")
    stt = VachanaSTT()
    done = set()
    if os.path.exists(out_f):
        done = {json.loads(l)["segment_id"] for l in open(out_f)}
    calls = 0
    with open(out_f, "a") as fh:
        for q in uncertain:
            sid = q["segment_id"]
            if sid in done: continue
            if calls + 3 > max_calls:
                print(f"hit credit cap ({max_calls} calls) — stopping TTA."); break
            s = segs.get(sid)
            if not s: continue
            x, _ = sf.read(s["segment_file"], dtype="float32", always_2d=False)
            if x.ndim > 1: x = x.mean(1)
            orig = q["gnani_transcript"]
            cers = {}
            for name, xp in perturb(x).items():
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                    sf.write(tf.name, np.clip(xp, -1, 1), SR, subtype="PCM_16")
                    tpath = tf.name
                t = transcribe_robust(stt, tpath); calls += 1
                os.unlink(tpath)
                cers[name] = cer(orig, t)
            vals = [c for c in cers.values() if c is not None]
            row = {"segment_id": sid, "tta_cers": cers,
                   "tta_mean_cer": round(sum(vals)/len(vals), 4) if vals else None,
                   "tta_max_cer": max(vals) if vals else None,
                   "tta_n_variants": len(vals)}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n"); fh.flush()
            if calls % 30 == 0: print(f"  {calls} TTA calls...")
    print(f"TTA done: {calls} calls used (cap {max_calls}) -> {out_f}")

if __name__ == "__main__":
    main()
