"""Render docs/final_report.md to docs/final_report.html and docs/final_report.pdf.

    pip install markdown==3.7
    python docs/build_report.py

Uses headless Microsoft Edge or Google Chrome to print the HTML to PDF.
"""
import base64
import re
import shutil
import subprocess
from pathlib import Path

import markdown

DOCS = Path(__file__).resolve().parent
SOURCE, HTML, PDF = DOCS / "final_report.md", DOCS / "final_report.html", DOCS / "final_report.pdf"
BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe", "msedge", "google-chrome", "chromium", "chrome"]
CSS = """
@page { size: Letter; margin: 0.9in 0.9in 0.85in; }
body { font-family: "Cambria", "Georgia", "Times New Roman", serif; font-size: 10.5pt; line-height: 1.4;
       color: #111; text-align: justify; }
.titleblock { text-align: center; margin-bottom: 14pt; }
.titleblock h1 { font-size: 17pt; line-height: 1.25; margin: 6pt 0 8pt; color: #111; }
.titleblock p { margin: 2pt 0; text-align: center; }
.course { font-size: 8.5pt; letter-spacing: 0.4pt; text-transform: uppercase; color: #555; }
.authors { font-size: 11pt; }
.date { font-size: 9.5pt; color: #444; }
.abstract { margin: 0 0.35in 12pt; font-size: 9.8pt; border-top: 1px solid #999; border-bottom: 1px solid #999;
            padding: 6pt 0; }
.diagram { font-family: Consolas, monospace; font-size: 8.4pt; border: 1px solid #999; padding: 7pt 9pt;
           margin: 8pt 0 2pt; text-align: left; background: #fafafa; }
.caption { font-size: 9pt; color: #333; text-align: center; margin: 2pt 0 10pt; }
.pagebreak { break-before: page; }
h2 { font-size: 13pt; margin: 16pt 0 5pt; color: #111; }
h3 { font-size: 11pt; margin: 11pt 0 4pt; font-style: italic; }
h2, h3 { break-after: avoid; page-break-after: avoid; }
p, li { margin: 3pt 0; }
table { border-collapse: collapse; margin: 6pt 0 2pt; font-size: 8.8pt; width: 100%; page-break-inside: avoid; text-align: left; }
th, td { border: 1px solid #c8c8c8; padding: 2.5pt 4pt; text-align: left; vertical-align: top; }
th { background: #eeeeee; }
img { max-width: 100%; display: block; margin: 6pt auto 2pt; page-break-inside: avoid; }
em { color: #444; }
code { font-family: Consolas, monospace; font-size: 8.6pt; background: #f4f4f4; padding: 0 2px; }
pre { background: #f4f4f4; padding: 6pt; font-size: 8pt; white-space: pre-wrap; }
pre { break-inside: avoid; }
table + p.caption { break-before: avoid; page-break-before: avoid; }
hr { border: none; border-top: 1px solid #ddd; margin: 10pt 0; }
"""


def embed_images(html):
    """Inline images as data URIs so the HTML and PDF stand alone."""
    def swap(match):
        path = (DOCS / match.group(1)).resolve()
        data = base64.b64encode(path.read_bytes()).decode()
        return f'src="data:image/png;base64,{data}"'
    return re.sub(r'src="([^"]+\.png)"', swap, html)


def main():
    body = markdown.markdown(SOURCE.read_text(encoding="utf-8"), extensions=["tables", "fenced_code", "md_in_html"])
    html = f'<!doctype html><html><head><meta charset="utf-8"><title>Toll or Bookkeeping? Final Project Report</title><style>{CSS}</style></head>' \
           f"<body>{embed_images(body)}</body></html>"
    HTML.write_text(html, encoding="utf-8")
    browser = next((b for b in BROWSERS if Path(b).exists() or shutil.which(b)), None)
    if browser is None:
        raise SystemExit(f"wrote {HTML}; no Edge or Chrome found to print the PDF")
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={PDF}", HTML.as_uri()], check=True, capture_output=True, timeout=120)
    print(f"wrote {HTML} and {PDF}")


if __name__ == "__main__":
    main()
