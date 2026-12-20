#!/usr/bin/env python3
"""
A second judge pass, for when the first one got rate-limited to death.

It keeps every signal already sitting in 05_quality.jsonl and only re-runs the
judge on the rows where it failed (_ok != True). The whole file gets rewritten
every FLUSH results so I can watch progress and lose nothing if I stop it. Light
concurrency plus the judge's own backoff is enough to stay off the rate limit.

Run: python src/rejudge.py <quality.jsonl> [workers]
"""
import sys, os, json, time, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, os.path.dirname(__file__))
from llm_judge import LLMJudge

FLUSH = 25
DELAY = 1.0   # min seconds between request starts (serial throttle to dodge RPM limit)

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

def bar(done, tot, t0):
    frac = done / tot if tot else 1
    b = int(40 * frac)
    rate = done / max(time.time() - t0, 1e-9)
    eta = (tot - done) / rate if rate else 0
    print(f"[{'#'*b}{'.'*(40-b)}] {done}/{tot} ({100*frac:.0f}%)  {rate:.1f}/s  ETA {eta/60:.1f}m", flush=True)

def main():
    qf = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    rows = [json.loads(l) for l in open(qf)]
    idx = {r["segment_id"]: i for i, r in enumerate(rows)}
    todo = [r["segment_id"] for r in rows if not r.get("judge", {}).get("_ok")]
    print(f"total {len(rows)} | already OK {len(rows)-len(todo)} | to judge {len(todo)} | workers {workers}")
    if not todo:
        print("nothing to judge."); return
    judge = LLMJudge()
    lock = threading.Lock()
    t0 = time.time(); done = 0

    def work(sid):
        r = rows[idx[sid]]
        t = time.time()
        v = judge.judge(r.get("gnani_transcript", ""), r.get("gnani_language"))
        dt = time.time() - t
        if dt < DELAY:
            time.sleep(DELAY - dt)   # throttle to stay under free-tier RPM
        return sid, v

    def flush():
        tmp = qf + ".tmp"
        with open(tmp, "w") as fh:
            for r in rows: fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, qf)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(work, s) for s in todo]):
            sid, v = fut.result()
            with lock:
                r = rows[idx[sid]]
                r["judge"] = v
                r["anomaly_flags"] = anomaly_flags(r)
                done += 1
                if done % FLUSH == 0:
                    flush(); bar(done, len(todo), t0)
    flush()
    ok = sum(1 for r in rows if r.get("judge", {}).get("_ok"))
    fail = len(rows) - ok
    print(f"\ndone in {time.time()-t0:.0f}s | judge OK: {ok}/{len(rows)} | still failed: {fail}")

if __name__ == "__main__":
    main()
