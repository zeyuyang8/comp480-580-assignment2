"""Render REPORT.md to REPORT.pdf (Markdown -> HTML -> headless Chrome).
Usage: uv run --with markdown python experiments/build_pdf.py"""
import re
import subprocess
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
CSS = """
@page { size: Letter; margin: 0.8in 0.75in; }
body { font-family: "Charter", "Georgia", serif; font-size: 10.5pt; line-height: 1.4; color: #111; }
h1 { font-size: 19pt; margin: 0 0 4pt; } h2 { font-size: 14pt; margin-top: 18pt; border-bottom: 1px solid #ccc; }
h3 { font-size: 11.5pt; margin-top: 14pt; } h2, h3 { break-after: avoid; }
code { font-family: "Menlo", monospace; font-size: 8.8pt; background: #f3f3f3; padding: 0 2px; }
pre { background: #f6f6f6; padding: 6pt 8pt; font-size: 8.5pt; white-space: pre-wrap; break-inside: avoid; }
pre code { background: none; }
table { border-collapse: collapse; font-size: 8.4pt; margin: 6pt 0; break-inside: avoid; }
th, td { border: 1px solid #bbb; padding: 2pt 5pt; } th { background: #eee; }
img { max-width: 100%; display: block; margin: 8pt auto; break-inside: avoid; }
blockquote { border-left: 3px solid #999; margin: 8pt 0; padding: 2pt 10pt; background: #fafafa; }
li { margin: 1.5pt 0; }
p:has(+ table), p:has(+ p > img) { break-after: avoid; }
"""


LIST = re.compile(r"^(> )?(\s*)([*-]|\d+\.) ")


def normalize_lists(md: str) -> str:
    """python-markdown needs a blank line before a list and 4-space nesting."""
    out, prev_list = [], False
    for line in md.splitlines():
        m = LIST.match(line)
        if m:
            q, ind = m.group(1) or "", m.group(2)
            line = q + " " * (len(ind) * 2) + line[len(q) + len(ind):]
            if not prev_list and out and out[-1].strip() not in ("", ">"):
                out.append(q.rstrip() if q else "")
            prev_list = True
        elif not line.strip() or not line.startswith((" ", "> ")):
            prev_list = False if not line.strip() or not line.startswith("  ") else prev_list
        out.append(line)
    return "\n".join(out)


def main():
    md = normalize_lists((ROOT / "REPORT.md").read_text())
    body = markdown.markdown(md, extensions=["tables", "fenced_code", "sane_lists"])
    html = ROOT / "REPORT.html"
    html.write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Assignment 2 Report</title>"
                    f"<style>{CSS}</style></head><body>{body}</body></html>")
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={ROOT / 'REPORT.pdf'}", html.as_uri()], check=True, capture_output=True)
    html.unlink()
    print("wrote", ROOT / "REPORT.pdf")


if __name__ == "__main__":
    main()
