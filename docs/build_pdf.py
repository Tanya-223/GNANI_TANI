#!/usr/bin/env python3
# builds the submission pdf: stitches the readme, the metrics report and the two
# appendices into one html, drops the svg diagram in inline, then lets headless
# chrome print it. i run this whenever the numbers or the diagram change.
import re, subprocess, os, markdown

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

SOURCES = ["README.md", "output/REPORT.md",
           "output/analysis/sensitivity.md", "output/analysis/global_speakers.md"]
md = "\n\n".join(open(p).read() for p in SOURCES)
body = markdown.markdown(md, extensions=["tables", "fenced_code", "sane_lists"])

# chrome won't resolve the relative svg path once the html lives in output/,
# so paste the svg straight in where it's first referenced. the readme and the
# report both link it, but in one combined pdf i only want to see it once.
svg = open("docs/architecture.svg").read()
svg = re.sub(r'<svg', '<svg style="max-width:640px;display:block;margin:10px auto"', svg, count=1)
body = re.sub(r'<img[^>]*architecture\.svg[^>]*>', svg, body, count=1)
body = re.sub(r'<img[^>]*architecture\.svg[^>]*>', '', body)  # drop any later copies

css = """
<style>
@page { size: A4; margin: 18mm 16mm; }
body{font-family:-apple-system,Helvetica,Arial,sans-serif;font-size:11px;line-height:1.5;color:#1a1a1a;}
h1{font-size:20px;border-bottom:2px solid #333;padding-bottom:4px;margin-top:22px;}
h2{font-size:15px;color:#b8360f;margin-top:18px;border-bottom:1px solid #ddd;padding-bottom:2px;}
h3{font-size:12.5px;margin-top:12px;}
table{border-collapse:collapse;width:100%;margin:8px 0;font-size:10px;}
th,td{border:1px solid #ccc;padding:4px 6px;text-align:left;}
th{background:#f3f3f3;}
code{background:#f4f4f4;padding:1px 4px;border-radius:3px;font-size:10px;}
li{margin:2px 0;} em{color:#555;}
</style>"""
html = f"<!doctype html><html><head><meta charset='utf-8'>{css}</head><body>{body}</body></html>"
open("output/_report.html", "w").write(html)

chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
subprocess.run([chrome, "--headless=new", "--no-pdf-header-footer",
                "--print-to-pdf=output/ASR_Dataset_Pipeline_Report.pdf",
                f"file://{ROOT}/output/_report.html"],
               stderr=subprocess.DEVNULL)
print("built output/ASR_Dataset_Pipeline_Report.pdf")
