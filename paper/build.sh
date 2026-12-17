#!/usr/bin/env bash
# Build paper/main.pdf (pdflatex + bibtex) in paper/build and copy the PDF next to the source.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
run() { pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex > build/pdflatex.log 2>&1 || { tail -30 build/pdflatex.log; exit 1; }; }
run
( cd build && BIBINPUTS=..: BSTINPUTS=..: bibtex main > bibtex.log 2>&1 ) || { cat build/bibtex.log; exit 1; }
run; run
cp build/main.pdf main.pdf
printf 'Built %s/main.pdf (%s)\n' "$PWD" "$(grep -oE '\([0-9]+ pages?' build/main.log | tail -1 | tr -d '(')"
grep -E "Overfull|undefined|multiply defined|unknown number key" build/main.log | sort | uniq -c || true
