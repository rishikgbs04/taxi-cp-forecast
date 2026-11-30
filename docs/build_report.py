"""Compile the NeurIPS-format report docs/neurips/main.tex to docs/final_report.pdf.

    python src/report_figures.py      # figures the report includes
    python docs/build_report.py

Needs a LaTeX engine on PATH: Tectonic (https://tectonic-typesetting.github.io, single executable, fetches
packages on first run) or latexmk with pdflatex. Set TECTONIC=/path/to/tectonic to use a copy not on PATH.
The style file docs/neurips/neurips_2026.sty is the official NeurIPS 2026 package from neurips.cc.
"""
import os
import shutil
import subprocess
from pathlib import Path

DOCS = Path(__file__).resolve().parent
SOURCE_DIR = DOCS / "neurips"
PDF = DOCS / "final_report.pdf"


def main():
    tectonic = os.environ.get("TECTONIC") or shutil.which("tectonic")
    if tectonic:
        command = [tectonic, "-X", "compile", "main.tex"]
    elif shutil.which("latexmk"):
        command = ["latexmk", "-pdf", "-interaction=nonstopmode", "main.tex"]
    else:
        raise SystemExit("no LaTeX engine found: install Tectonic or a TeX distribution with latexmk")
    subprocess.run(command, cwd=SOURCE_DIR, check=True)
    shutil.copyfile(SOURCE_DIR / "main.pdf", PDF)
    print(f"wrote {PDF}")


if __name__ == "__main__":
    main()
