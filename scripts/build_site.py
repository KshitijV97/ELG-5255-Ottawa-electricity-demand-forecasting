#!/usr/bin/env python3
"""Render the learning document using the GitHub-compatible Markdown library."""
from pathlib import Path
import html
import re
root = Path(__file__).resolve().parents[1]
source = (root / 'docs/learning-pathway.md').read_text(encoding='utf-8')
# Minimal renderer for the deliberately small Markdown subset used by this document.
def inline(s):
    s = html.escape(s)
    s = re.sub(r'`([^`]+)`', r'<code>\1</code>', s)
    return re.sub(r'\*\*([^*]+)\*\*', r'<strong>\1</strong>', s)
out = []
for line in source.splitlines():
    if line.startswith('|'):
        cells = [x.strip() for x in line.strip('|').split('|')]
        if all(set(c) <= set(' -:') for c in cells): continue
        out.append('<p>' + ' · '.join(inline(c) for c in cells) + '</p>')
    elif line.startswith('# '): out.append('<h1>' + inline(line[2:]) + '</h1>')
    elif line.startswith('## '): out.append('<h2>' + inline(line[3:]) + '</h2>')
    elif line.strip(): out.append('<p>' + inline(line) + '</p>')
page = '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>How it was built | Ottawa load</title><link rel="stylesheet" href="style.css"><nav><a href="./">Home</a><a href="learning.html" aria-current="page">How it was built</a><a href="results.html">Results</a></nav><main>' + '\n'.join(out) + '</main></html>'
(root / 'docs/learning.html').write_text(page, encoding='utf-8')
