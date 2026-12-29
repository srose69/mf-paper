#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
# Builds mf-arxiv.tar.gz, the arXiv source package: mf.tex, mf.bbl and exactly the figures and tables the paper reads.
# arXiv compiles with pdflatex and takes the bibliography from mf.bbl, so the package needs no BibTeX run and no refs.bib.
# Usage: ./make_arxiv.sh      (needs pdflatex and bibtex; builds in .arxiv-build, which is removed on success and kept on failure)
set -euo pipefail
cd "$(dirname "$0")"
for tool in pdflatex bibtex tar; do command -v "$tool" > /dev/null || { echo "$tool not found" >&2; exit 1; }; done
work=.arxiv-build
fail() { echo "$1 failed, end of $2 (in $work):" >&2; tail -n 30 "$2" >&2; exit 1; }
rm -rf "$work"; mkdir "$work"
cp mf.tex refs.bib "$work"/ && cp -r figs tables "$work"/
cd "$work"
pdflatex -recorder -interaction=nonstopmode mf.tex > /dev/null || fail pdflatex mf.log
bibtex mf > /dev/null || fail bibtex mf.blg
pdflatex -recorder -interaction=nonstopmode mf.tex > /dev/null || fail pdflatex mf.log
pdflatex -recorder -interaction=nonstopmode mf.tex > /dev/null || fail pdflatex mf.log
if grep -q "undefined" mf.log; then grep "undefined" mf.log >&2; echo "undefined references or citations, see $work/mf.log" >&2; exit 1; fi
{ echo mf.tex; echo mf.bbl; awk '$1 == "INPUT" { sub(/^\.\//, "", $2); if ($2 ~ /^(figs|tables)\//) print $2 }' mf.fls; } | sort -u > files.txt
[ -s mf.bbl ] || { echo "mf.bbl is empty or missing" >&2; exit 1; }
grep -q '^figs/' files.txt && grep -q '^tables/' files.txt || { echo "the file list has no figures or no tables, see $work/files.txt" >&2; exit 1; }
tar -czf ../mf-arxiv.tar.gz -T files.txt
n=$(wc -l < files.txt)
cd ..
rm -rf "$work"
echo "mf-arxiv.tar.gz: $n files, $(du -h mf-arxiv.tar.gz | cut -f1)"
