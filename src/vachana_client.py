#!/usr/bin/env python3
"""
Little client for the Gnani/Vachana STT API (my primary ASR + language ID).

Auth took me a while to pin down: it's just X-API-Key-ID: <key> in the header,
no org id at all (the x-api-token + org-id route in the older docs was a dead
end). You POST the wav as multipart audio_file with language_code=indic-auto and
it comes back with {success, transcript, detected_language_code, model,
processing_time}.

Languages: as/bn/en/gu/hi/kn/ml/mr/pa/ta/te-IN, plus indic-auto to let it pick.
Creds live in config/.env. Quick test: python src/vachana_client.py <wav>
"""
import os, sys, json, requests
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / "config" / ".env"
SUPPORTED = {"as-IN","bn-IN","en-IN","gu-IN","hi-IN","kn-IN","ml-IN",
             "mr-IN","pa-IN","ta-IN","te-IN"}

def load_env():
    env = {}
    if ENV.exists():
        for line in ENV.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    return env

class VachanaSTT:
    def __init__(self):
        e = load_env()
        self.url = e.get("VACHANA_STT_URL", "https://api.vachana.ai/stt/v3")
        self.key = e.get("VACHANA_API_KEY", "")
        if not self.key:
            raise RuntimeError("VACHANA_API_KEY missing in config/.env")

    def _headers(self):
        return {"X-API-Key-ID": self.key}

    def transcribe(self, wav_path, language_code="indic-auto", timeout=120):
        with open(wav_path, "rb") as fh:
            files = {"audio_file": (os.path.basename(wav_path), fh, "audio/wav")}
            data = {"language_code": language_code}
            r = requests.post(self.url, headers=self._headers(),
                              files=files, data=data, timeout=timeout)
        try:
            body = r.json()
        except Exception:
            body = {"raw": r.text[:300]}
        return r.status_code, body

if __name__ == "__main__":
    stt = VachanaSTT()
    wav = sys.argv[1] if len(sys.argv) > 1 else "data/work/audio_002.wav"
    code, body = stt.transcribe(wav)
    print(f"HTTP {code}")
    print(json.dumps(body, indent=2, ensure_ascii=False))
