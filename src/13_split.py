#!/usr/bin/env python3
"""
Turn the accept set into a trainer-ready, speaker-disjoint train/val split.

Two things a real ASR trainer wants that the raw accept.jsonl doesn't give it:
a validation split where no speaker is shared with train (otherwise the dev
score is a lie), and the field names toolkits like NeMo/ESPnet/HF expect
(audio_filepath / text / duration). This writes both.

I split per language so val stays multilingual, and I assign whole speakers to
one side or the other (keyed on the global speaker id) so a voice never lands in
both. Target is ~10% of each language's audio in val.

Run: python src/13_split.py [val_fraction]
"""
import sys, os, json, collections, random

DS = "output/dataset"
VAL_FRAC = float(sys.argv[1]) if len(sys.argv) > 1 else 0.10
random.seed(13)

def spk_key(r):
    # prefer the cross-recording id so one person is one speaker everywhere
    return r.get("speaker_id_global") or r.get("speaker_id_local")

def trainer_row(r):
    return {
        "audio_filepath": r["audio_file"],
        "text": r["transcript"],
        "duration": r["duration_sec"],
        "language": r["language"],
        "speaker_id": spk_key(r),
    }

def main():
    recs = [json.loads(l) for l in open(f"{DS}/accept.jsonl")]
    # each speaker -> its segments, and the language it mostly speaks
    by_spk = collections.defaultdict(list)
    for r in recs:
        by_spk[spk_key(r)].append(r)
    spk_lang = {s: collections.Counter(x["language"] for x in segs).most_common(1)[0][0]
                for s, segs in by_spk.items()}
    spk_dur = {s: sum(x["duration_sec"] or 0 for x in segs) for s, segs in by_spk.items()}

    # within each language, hold out whole speakers for val until ~VAL_FRAC of
    # its audio. I go in random order for a representative mix, and I skip any one
    # speaker that alone is a big chunk of the language (>25%) so the dominant
    # voices stay in train where the diversity and volume belong.
    val_spk = set()
    lang_spks = collections.defaultdict(list)
    for s, lang in spk_lang.items():
        lang_spks[lang].append(s)
    for lang, spks in lang_spks.items():
        if len(spks) < 2:
            continue  # only one speaker of this language: keep it in train
        random.shuffle(spks)
        total = sum(spk_dur[s] for s in spks)
        got = 0.0
        for s in spks:
            if got >= VAL_FRAC * total:
                break
            if spk_dur[s] > 0.25 * total:
                continue  # dominant voice: leave it in train
            val_spk.add(s); got += spk_dur[s]

    train = [r for r in recs if spk_key(r) not in val_spk]
    val   = [r for r in recs if spk_key(r) in val_spk]

    for name, rows in [("train", train), ("val", val)]:
        with open(f"{DS}/{name}.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps(trainer_row(r), ensure_ascii=False) + "\n")

    # sanity: no speaker may appear on both sides
    tr_spk = {spk_key(r) for r in train}
    overlap = tr_spk & val_spk
    assert not overlap, f"LEAK: speakers in both splits: {overlap}"

    def summ(rows):
        h = sum(r["duration_sec"] or 0 for r in rows) / 3600
        langs = collections.Counter(r["language"] for r in rows)
        return h, len(rows), dict(sorted(langs.items(), key=lambda kv: -kv[1]))

    th, tn, tl = summ(train); vh, vn, vl = summ(val)
    print(f"speaker-disjoint split (val target {VAL_FRAC:.0%} per language)")
    print(f"  train: {tn:4d} segs  {th:.2f} h  {len(tr_spk)} speakers")
    print(f"  val  : {vn:4d} segs  {vh:.2f} h  {len(val_spk)} speakers")
    print(f"  no speaker overlap: OK")
    print(f"  train langs: {tl}")
    print(f"  val   langs: {vl}")
    print(f"  written -> {DS}/train.jsonl, {DS}/val.jsonl")

if __name__ == "__main__":
    main()
