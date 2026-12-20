#!/usr/bin/env python3
"""
Redo the judge calibration properly, across all the languages.

My first calibration leaned on about 50 Kannada segments, which flattered the
numbers. This one samples a fixed quota per language across the 5 main ones, and
on purpose pulls in some flagged/low-score segments so there are real negatives
to learn from, then reports how well the cheap signals track the judge: overall
and per-language AUC and Cohen's kappa.

It runs serial and throttled (Gemini's free tier hates concurrency) and flushes
back into 05_quality.jsonl as it goes, so it's resumable, with a hard cap on new
calls.

Run: python src/12_calibrate.py [per_language] [max_new_calls]
"""
import sys, os, json, time, random, collections
sys.path.insert(0, os.path.dirname(__file__))
from llm_judge import LLMJudge

DELAY = 1.2
LANGS = ["kn-IN", "ta-IN", "bn-IN", "gu-IN", "hi-IN"]

def anomaly_flags(r):
    f = []
    if not r.get("gnani_transcript"): f.append("empty")
    if r.get("char_rate") is not None and r["char_rate"] < 1.5: f.append("too_sparse")
    if r.get("max_word_repeat_ratio", 0) > 0.5: f.append("repetition_loop")
    if r.get("script_consistency") is not None and r["script_consistency"] < 0.6: f.append("script_mismatch")
    if r.get("est_snr_db") is not None and r["est_snr_db"] < 8: f.append("low_snr")
    j = r.get("judge", {})
    if j.get("hallucination"): f.append("judge_hallucination")
    if j.get("complete") is False: f.append("judge_incomplete")
    return f

def rule_score(r):
    f = r.get("anomaly_flags", [])
    if "empty" in f: return 0.0
    if "repetition_loop" in f: return 0.1
    s = 1.0
    if "script_mismatch" in f: s -= 0.5
    if "too_sparse" in f: s -= 0.35
    if "low_snr" in f: s -= 0.2
    cr = r.get("char_rate")
    if cr is not None and (cr < 3 or cr > 25): s -= 0.25
    sc = r.get("script_consistency")
    if sc is not None: s -= (1 - sc) * 0.3
    return max(0.0, min(1.0, s))

def main():
    per_lang = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    max_new = int(sys.argv[2]) if len(sys.argv) > 2 else 170
    qf = "output/manifests/05_quality.jsonl"
    rows = [json.loads(l) for l in open(qf)]
    idx = {r["segment_id"]: i for i, r in enumerate(rows)}
    rng = random.Random(42)

    # build stratified target set: per language, include flagged (negatives) + random clean
    by_lang = collections.defaultdict(list)
    for r in rows:
        if r.get("gnani_language") in LANGS:
            by_lang[r["gnani_language"]].append(r)
    target = []
    for lng in LANGS:
        pool = by_lang[lng]
        flagged = [r for r in pool if r.get("anomaly_flags")]
        clean = [r for r in pool if not r.get("anomaly_flags")]
        rng.shuffle(flagged); rng.shuffle(clean)
        pick = flagged[:per_lang//3] + clean[:per_lang - len(flagged[:per_lang//3])]
        target += pick
    # only those not yet judged
    todo = [r for r in target if not r.get("judge", {}).get("_ok")][:max_new]
    print(f"stratified target: {len(target)} | to judge now: {len(todo)} (cap {max_new})")

    judge = LLMJudge()
    t0 = time.time(); done = 0
    for r in todo:
        t = time.time()
        v = judge.judge(r.get("gnani_transcript", ""), r.get("gnani_language"))
        rows[idx[r["segment_id"]]]["judge"] = v
        rows[idx[r["segment_id"]]]["anomaly_flags"] = anomaly_flags(rows[idx[r["segment_id"]]])
        done += 1
        if done % 20 == 0:
            tmp = qf + ".tmp"
            with open(tmp, "w") as fh:
                for rr in rows: fh.write(json.dumps(rr, ensure_ascii=False) + "\n")
            os.replace(tmp, qf)
            print(f"  judged {done}/{len(todo)} ({done/(time.time()-t0):.2f}/s)")
        dt = time.time() - t
        if dt < DELAY: time.sleep(DELAY - dt)
    with open(qf, "w") as fh:
        for rr in rows: fh.write(json.dumps(rr, ensure_ascii=False) + "\n")

    # ---- calibration report on ALL judged ----
    from sklearn.metrics import roc_auc_score, cohen_kappa_score
    judged = [r for r in rows if r.get("judge", {}).get("_ok") and
              r["judge"].get("verdict") in ("accept", "reject")]
    print(f"\n=== EXPANDED CALIBRATION (judged accept/reject: {len(judged)}) ===")
    def calc(subset):
        y = [1 if r["judge"]["verdict"] == "accept" else 0 for r in subset]
        s = [rule_score(r) for r in subset]
        if len(set(y)) < 2: return None
        kb = [1 if x >= 0.7 else 0 for x in s]
        return roc_auc_score(y, s), cohen_kappa_score(kb, y), len(subset), sum(y), len(subset)-sum(y)
    o = calc(judged)
    if o: print(f"OVERALL: AUC={o[0]:.3f} kappa={o[1]:.3f} (n={o[2]}, {o[3]} accept / {o[4]} reject)")
    print("per language:")
    for lng in LANGS:
        sub = [r for r in judged if r.get("gnani_language") == lng]
        c = calc(sub)
        if c: print(f"  {lng}: AUC={c[0]:.3f} kappa={c[1]:.3f} (n={c[2]}, {c[3]}/{c[4]})")
        else: print(f"  {lng}: n={len(sub)} (need both classes)")

if __name__ == "__main__":
    main()
