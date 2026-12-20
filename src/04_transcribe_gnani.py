#!/usr/bin/env python3
"""
Stages 2+3, the core of the whole thing: Gnani/Vachana Prisma gives me the
transcript and the detected language in a single call.

The fiddly bit is that the Vachana edge sits behind Cloudflare, which throttles
bursts and hands back an HTML 403 block page instead of JSON. I treat those as
"back off and try again", not as failures; the only things I actually give up on
are a genuine JSON auth error (bad key or scope) or running out of quota.
Everything runs serially because the API quietly returns empty under
concurrency, and it's resumable so a restart doesn't re-spend credits. An empty
result gets one more attempt in case it was just a dropped call.

Run: python src/04_transcribe_gnani.py <segments.jsonl> <out.jsonl> [limit]
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(__file__))
from vachana_client import VachanaSTT

RATE_DELAY = 0.8          # min seconds between requests (throttle)
BACKOFFS = [5, 10, 20, 40]  # seconds to wait on a rate-limit block
QUOTA_HINTS = ("quota", "limit", "credit", "exceed", "insufficient")

def is_html_block(body):
    return isinstance(body, dict) and "raw" in body and "<!DOCTYPE html" in body.get("raw", "")

def main():
    seg_manifest, out_path = sys.argv[1], sys.argv[2]
    limit = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].strip() else None
    segs = [json.loads(l) for l in open(seg_manifest)]
    if limit:
        segs = segs[:limit]
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(l)["segment_id"] for l in open(out_path)}
    todo = [s for s in segs if s["segment_id"] not in done]
    print(f"to transcribe: {len(todo)} (skipping {len(done)} done)")

    stt = VachanaSTT()
    ok = err = blocks = 0
    t0 = time.time()
    with open(out_path, "a") as fh:
        for i, s in enumerate(todo, 1):
            row = None
            for attempt in range(5):
                t_req = time.time()
                try:
                    code, body = stt.transcribe(s["segment_file"])
                except Exception as e:
                    if attempt == 4:
                        row = {"segment_id": s["segment_id"], "error": f"exc:{str(e)[:150]}"}
                    time.sleep(RATE_DELAY); continue
                # rate-limit block page -> back off and retry
                if code in (403, 429) and is_html_block(body):
                    blocks += 1
                    wait = BACKOFFS[min(attempt, len(BACKOFFS)-1)]
                    print(f"  rate-limited (attempt {attempt+1}), backing off {wait}s...")
                    time.sleep(wait); continue
                # real auth/scope error (JSON) -> fatal
                if code in (401, 403) and isinstance(body, dict) and "raw" not in body:
                    print(f"!! FATAL auth error {code}: {body}")
                    row = {"segment_id": s["segment_id"], "error": f"AUTH_{code}:{body}"}
                    fh.write(json.dumps(row) + "\n"); fh.flush()
                    print(f"\nABORT: {ok} ok before auth failure."); return
                # API-level failure
                if isinstance(body, dict) and not body.get("success", True):
                    msg = json.dumps(body).lower()
                    if any(h in msg for h in QUOTA_HINTS):
                        print(f"!! QUOTA/credit exhausted: {body}")
                        row = {"segment_id": s["segment_id"], "error": f"quota:{body}"}
                        fh.write(json.dumps(row) + "\n"); fh.flush()
                        print(f"\nABORT: {ok} ok before quota limit."); return
                    row = {"segment_id": s["segment_id"], "error": f"api:{body.get('error')}"}
                    break
                # success; retry once if empty (concurrency/drop)
                if body.get("transcript", "").strip() or attempt >= 1:
                    row = {
                        "segment_id": s["segment_id"],
                        "gnani_transcript": body.get("transcript", "").strip(),
                        "gnani_language": body.get("detected_language_code"),
                        "gnani_model": body.get("model"),
                        "processing_time": body.get("processing_time"),
                        "http": code,
                    }
                    break
                # empty -> brief pause then retry
                time.sleep(RATE_DELAY)
            if row is None:
                row = {"segment_id": s["segment_id"], "error": "max_retries"}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n"); fh.flush()
            if "error" in row: err += 1
            else: ok += 1
            if (ok + err) % 50 == 0:
                print(f"  {ok} ok / {err} err / {blocks} rate-blocks ({ok/(time.time()-t0):.1f}/s)")
            # throttle
            dt = time.time() - t_req
            if dt < RATE_DELAY:
                time.sleep(RATE_DELAY - dt)
    print(f"\ndone: {ok} ok, {err} err, {blocks} rate-blocks handled, {time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
