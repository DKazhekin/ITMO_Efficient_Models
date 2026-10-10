#!/usr/bin/env bash
# Build report.pdf (pandoc + xelatex) and slides.pdf (Marp + Chrome) from their Markdown sources.
set -euo pipefail
cd "$(dirname "$0")"
pandoc report.md -o report.pdf --pdf-engine=xelatex -H assets/report_header.tex \
  -V mainfont="PT Serif" -V sansfont="PT Sans" -V monofont="Menlo" -V mathfont="STIX Two Math" \
  -V geometry:margin=2cm -V fontsize=11pt -V colorlinks=true
npx -y @marp-team/marp-cli@latest slides.md --pdf --allow-local-files -o slides.pdf
