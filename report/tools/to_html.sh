#!/bin/bash
set -e
cd "$(dirname "$0")"
PANDOC=$(~/.venvs/docx-eq/bin/python -c 'import pypandoc; print(pypandoc.get_pandoc_path())')
"$PANDOC" "$1" -f docx -t html5 --mathml --standalone --embed-resources --css report.css \
  --metadata title='Diffusion Policy with a Hybrid SSM World Model for Push-T' -o report.html
ls -la report.html
echo "math elements: $(grep -o '<math' report.html | wc -l)"
echo "img elements: $(grep -o '<img' report.html | wc -l)"
