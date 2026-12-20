#!/usr/bin/env python3
# quick one-off i wrote to draw the pipeline flowchart as an svg.
# kept it as a script so the diagram regenerates if i rename a stage.
import html

W = 1060
AX = 300          # left edge of the main stage boxes
BW = 360          # box width
NUMX = 250        # stage-number circle centre
TOOLX = 690       # tool/engine note, left-aligned

# (title, engine/tool note, is this the "my own idea" stage)
INPUT = ("82 raw .wav recordings  ·  2 GB  ·  ~5.5 h  ·  multi-speaker telephony", None)
STAGES = [
    ("0  Normalise audio",            "ffmpeg → 16 kHz mono PCM",                     False),
    ("1  Voice-activity detection",   "Silero VAD (ONNX)",                            False),
    ("2  Diarize + segment",          "SpeechBrain ECAPA + agglomerative clustering", False),
    ("3  Transcribe + language ID",   "Gnani Prisma v3.0  (indic-auto)",              False),
    ("4  Reference-free quality",     "SNR · char-rate · script  +  TTA drift  +  LLM-judge", True),
    ("5  Anomaly / hallucination",    "empty · sparse · repetition · script-mismatch", False),
    ("6  Arbitrate + tier",           "cheap-signal score  ⊕  TTA  ⊕  judge veto",    False),
]

TIERS = [
    ("accept", "1,988 · 4.59 h\ntraining-ready", "#e7f4ea", "#1e7a3d"),
    ("review", "100\nhuman queue",               "#fff6e0", "#b5820a"),
    ("reject", "51\ndropped",                     "#fcebea", "#c0392b"),
]

svg = []
def add(s): svg.append(s)

# measure height as we go
pad = 26
y = 70

NODE_H = 50
HI_H = 64
GAP = 30

def esc(t): return html.escape(t)

positions = []  # (cy_top, cy_bottom, is_hi)

# --- input bar ---
in_h = 40
add(f'<rect x="{AX-40}" y="{y}" width="{BW+80}" height="{in_h}" rx="6" '
    f'fill="#2b3a4a" />')
add(f'<text x="{AX+BW/2}" y="{y+in_h/2+4}" text-anchor="middle" '
    f'fill="#ffffff" font-size="12.5" font-weight="600">{esc(INPUT[0])}</text>')
prev_bottom = y + in_h
y += in_h + GAP

for i, (title, tool, hi) in enumerate(STAGES):
    h = HI_H if hi else NODE_H
    fill = "#fff1e8" if hi else "#eef3f8"
    stroke = "#b8360f" if hi else "#4a647e"
    tw = "2" if hi else "1.3"
    # connector from previous
    add(f'<line x1="{AX+BW/2}" y1="{prev_bottom}" x2="{AX+BW/2}" y2="{y}" '
        f'stroke="#7d8 b" />'.replace("7d8 b", "7d8b9c"))
    add(f'<polygon points="{AX+BW/2-5},{y-1} {AX+BW/2+5},{y-1} {AX+BW/2},{y+6}" fill="#7d8b9c"/>')
    # box
    add(f'<rect x="{AX}" y="{y}" width="{BW}" height="{h}" rx="7" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{tw}"/>')
    add(f'<text x="{AX+18}" y="{y+ (26 if hi else 20)}" fill="#16222e" '
        f'font-size="13.5" font-weight="700">{esc(title)}</text>')
    if hi:
        add(f'<text x="{AX+18}" y="{y+46}" fill="#b8360f" font-size="10.5" '
            f'font-weight="600">my additions: single-model self-consistency + judge calibration</text>')
    # tool note on the right
    if tool:
        add(f'<text x="{TOOLX}" y="{y+h/2+4}" fill="#5a6b7a" font-size="10.5">{esc(tool)}</text>')
    prev_bottom = y + h
    y += h + GAP

# --- branch into three tiers ---
branch_y = prev_bottom + 14
tier_top = branch_y + 26
tier_w = 170
gap = (BW+80 - 3*tier_w) / 2
xs = [AX-40 + k*(tier_w+gap) for k in range(3)]
centre = AX + BW/2
# vertical stub
add(f'<line x1="{centre}" y1="{prev_bottom}" x2="{centre}" y2="{branch_y}" stroke="#7d8b9c"/>')
# horizontal distributor
add(f'<line x1="{xs[0]+tier_w/2}" y1="{branch_y}" x2="{xs[2]+tier_w/2}" y2="{branch_y}" stroke="#7d8b9c"/>')
tier_h = 54
for (lbl, sub, fill, stroke), x in zip(TIERS, xs):
    cx = x + tier_w/2
    add(f'<line x1="{cx}" y1="{branch_y}" x2="{cx}" y2="{tier_top}" stroke="#7d8b9c"/>')
    add(f'<polygon points="{cx-5},{tier_top-1} {cx+5},{tier_top-1} {cx},{tier_top+6}" fill="#7d8b9c"/>')
    add(f'<rect x="{x}" y="{tier_top}" width="{tier_w}" height="{tier_h}" rx="7" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="1.6"/>')
    add(f'<text x="{cx}" y="{tier_top+20}" text-anchor="middle" fill="{stroke}" '
        f'font-size="13" font-weight="700">{esc(lbl)}</text>')
    for k, line in enumerate(sub.split("\n")):
        add(f'<text x="{cx}" y="{tier_top+34+k*12}" text-anchor="middle" '
            f'fill="#4a5560" font-size="9.5">{esc(line)}</text>')

out_y = tier_top + tier_h + GAP
add(f'<text x="{centre}" y="{out_y+4}" text-anchor="middle" fill="#16222e" '
    f'font-size="12" font-weight="600">→ speaker-wise, language-tagged, confidence-scored ASR dataset + metadata</text>')

total_h = out_y + 24
header = (f'<text x="{centre}" y="38" text-anchor="middle" fill="#16222e" '
         f'font-size="17" font-weight="700">Multilingual ASR dataset-curation pipeline</text>'
         f'<text x="{centre}" y="56" text-anchor="middle" fill="#8a97a3" '
         f'font-size="10.5">Gnani-first · reference-free validation · reproducible (config hash per segment)</text>')

doc = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {int(total_h)}" '
       f'font-family="-apple-system, Helvetica, Arial, sans-serif">'
       f'<rect x="0" y="0" width="{W}" height="{int(total_h)}" fill="#ffffff"/>'
       f'{header}{"".join(svg)}</svg>')

open("docs/architecture.svg", "w").write(doc)
print("wrote docs/architecture.svg", len(doc), "bytes, height", int(total_h))
