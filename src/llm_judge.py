#!/usr/bin/env python3
"""
The LLM-judge (Gemini, through its OpenAI-compatible endpoint).

I use this to grade a transcript with nothing to compare it against: given the
text and the language it's meant to be, it rates fluency and completeness and
says whether it smells like a hallucination, all as strict JSON. The whole point
is that it works across Indic scripts, where comparing strings
character-by-character tells you nothing.

Runs on my Gemini key, not Gnani credits. Quick test: python src/llm_judge.py
"""
import os, sys, json, time, requests
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / "config" / ".env"

LANG_NAMES = {"as-IN":"Assamese","bn-IN":"Bengali","en-IN":"Indian English",
    "gu-IN":"Gujarati","hi-IN":"Hindi","kn-IN":"Kannada","ml-IN":"Malayalam",
    "mr-IN":"Marathi","pa-IN":"Punjabi","ta-IN":"Tamil","te-IN":"Telugu"}

def load_env():
    env = {}
    for line in ENV.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1); env[k.strip()] = v.strip()
    return env

SYS = (
"You are a strict quality rater for ASR (speech-to-text) training data. "
"You are given one transcript and the language it is supposed to be in. "
"There is NO reference transcript. Judge ONLY from the text itself.\n"
"Return STRICT JSON with keys:\n"
'  "fluency": 1-5 (5 = natural, well-formed in the stated language),\n'
'  "complete": true/false (false if it looks cut off mid-word/mid-sentence),\n'
'  "hallucination": true/false (true if gibberish, repeated loops, or clearly not the stated language),\n'
'  "verdict": "accept" | "review" | "reject",\n'
'  "reason": short phrase.\n'
"accept = clean & usable; reject = unusable; review = unsure/borderline. "
"Output ONLY the JSON object.")

class LLMJudge:
    def __init__(self):
        e = load_env()
        self.base = e["LLM_BASE_URL"].rstrip("/") + "/"
        self.key = e["LLM_API_KEY"]
        self.model = e.get("LLM_MODEL", "gemini-3.5-flash-lite")

    def judge(self, transcript, language_code, timeout=40, retries=5):
        lang = LANG_NAMES.get(language_code, language_code or "unknown")
        if not (transcript or "").strip():
            return {"fluency":1,"complete":False,"hallucination":False,
                    "verdict":"reject","reason":"empty transcript","_ok":True}
        user = f"Language: {lang}\nTranscript:\n{transcript}"
        payload = {"model": self.model, "temperature": 0,
                   "messages":[{"role":"system","content":SYS},
                               {"role":"user","content":user}]}
        last = ""
        for attempt in range(retries):
            try:
                r = requests.post(self.base + "chat/completions",
                                  headers={"Authorization": f"Bearer {self.key}",
                                           "Content-Type":"application/json"},
                                  json=payload, timeout=timeout)
                if r.status_code in (429, 500, 502, 503, 529):   # rate/limit/transient
                    time.sleep(min(2 ** attempt, 20)); last = f"http{r.status_code}"; continue
                data = r.json()
                if not isinstance(data, dict) or "choices" not in data:
                    time.sleep(min(2 ** attempt, 20)); last = f"badbody:{str(data)[:60]}"; continue
                txt = data["choices"][0]["message"]["content"].strip()
                txt = txt.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
                out = json.loads(txt)
                out["_ok"] = True
                return out
            except Exception as e:
                last = str(e)[:80]
                time.sleep(min(2 ** attempt, 20))
        return {"verdict":"review","reason":f"judge_error:{last}","_ok":False}

if __name__ == "__main__":
    j = LLMJudge()
    tests = [
        ("ಇವತ್ತೊಂದು ಸಾಮಾನ್ಯವಾದಂಥ ಒಂದು ವಿಚಾರ ತಂದಿದ್ದೀನಿ.", "kn-IN"),   # clean Kannada
        ("the the the the the the the", "en-IN"),                      # repetition/halluc
        ("नमस्ते आप कैसे", "hi-IN"),                                   # possibly cut off
        ("", "ta-IN"),                                                 # empty
    ]
    for t, lc in tests:
        print(f"[{lc}] {t[:40]!r}")
        print("   ->", json.dumps(j.judge(t, lc), ensure_ascii=False))
