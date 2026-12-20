#!/usr/bin/env python3
"""
Stage 0: get all the raw recordings onto a common footing.

The sample files are a mix (16/44.1/48 kHz, a few stereo, and one with a busted
WAVE_EXTENSIBLE header that only ffmpeg would open), so I run everything through
ffmpeg to 16 kHz mono 16-bit PCM. I also note each file's original properties
here, since that's what the metadata back in stage 7 ends up building on.

Run: python src/00_normalize.py <raw_dir> <work_dir> <manifest_out.jsonl>
"""
import sys, os, json, glob, subprocess, hashlib, datetime, shutil

TARGET_SR = 16000
TARGET_CH = 1

def ffprobe_json(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=sample_rate,channels,codec_name:format=duration",
         "-of", "json", path],
        capture_output=True, text=True)
    try:
        return json.loads(out.stdout)
    except Exception:
        return {}

def main():
    raw_dir, work_dir, manifest_out = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(os.path.dirname(manifest_out), exist_ok=True)
    files = sorted(glob.glob(os.path.join(raw_dir, "*.wav")))
    rows, skipped = [], []
    for f in files:
        info = ffprobe_json(f)
        streams = info.get("streams", [{}])
        st = streams[0] if streams else {}
        orig_sr = int(st.get("sample_rate", 0) or 0)
        orig_ch = int(st.get("channels", 0) or 0)
        codec = st.get("codec_name", "")
        try:
            dur = float(info.get("format", {}).get("duration", 0.0))
        except Exception:
            dur = 0.0
        base = os.path.splitext(os.path.basename(f))[0]
        out_path = os.path.join(work_dir, base + ".wav")
        # if it's basically silent there's nothing worth transcribing
        if dur < 0.2:
            skipped.append((base, f"too_short:{dur:.3f}s"))
            continue
        # the actual conversion
        r = subprocess.run(
            ["ffmpeg", "-y", "-i", f, "-ac", str(TARGET_CH),
             "-ar", str(TARGET_SR), "-sample_fmt", "s16", out_path],
            capture_output=True, text=True)
        if r.returncode != 0:
            skipped.append((base, "ffmpeg_fail"))
            continue
        with open(out_path, "rb") as fh:
            md5 = hashlib.md5(fh.read()).hexdigest()[:12]
        rows.append({
            "recording_id": base,
            "source_file": os.path.relpath(f),
            "normalized_file": os.path.relpath(out_path),
            "orig_sample_rate": orig_sr,
            "orig_channels": orig_ch,
            "orig_codec": codec,
            "duration_sec": round(dur, 3),
            "sample_rate": TARGET_SR,
            "channels": TARGET_CH,
            "content_md5": md5,
            "normalized_at": datetime.datetime.now().isoformat(timespec="seconds"),
        })
    with open(manifest_out, "w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    tot = sum(r["duration_sec"] for r in rows)
    print(f"normalized: {len(rows)} files | total {tot/3600:.2f} h")
    print(f"skipped: {len(skipped)} -> {skipped}")
    print(f"manifest: {manifest_out}")

if __name__ == "__main__":
    main()
