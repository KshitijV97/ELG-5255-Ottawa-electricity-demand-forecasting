#!/usr/bin/env python3
"""Render the learning track's small Markdown subset and Mermaid diagrams offline."""
from pathlib import Path
from html import escape
import re

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs'

def inline(text):
    text = escape(text)
    text = re.sub(r'\[([^]]+)\]\(([^)]+)\)', r'<a href="\2">\1</a>', text)
    text = re.sub(r'`([^`]+)`', r'<code>\1</code>', text)
    return re.sub(r'\*\*([^*]+)\*\*', r'<strong>\1</strong>', text)

def slug(text):
    return re.sub(r'[^\w -]', '', text.lower()).strip().replace(' ', '-')

def diagram(source):
    """Render the simple directed Mermaid flowcharts used in this track as SVG."""
    lines = source.splitlines()
    if not lines or not re.fullmatch(r'flowchart (LR|TD)', lines[0].strip()):
        raise ValueError('Unsupported Mermaid diagram')
    labels, edges = {}, []
    endpoint = r'([A-Za-z][A-Za-z0-9]*)(?:\[([^]]+)\])?'
    for line in lines[1:]:
        match = re.fullmatch(r'\s*' + endpoint + r'\s*-->\s*' + endpoint + r'\s*', line)
        if not match:
            raise ValueError(f'Unsupported Mermaid edge: {line}')
        a, alabel, b, blabel = match.groups()
        if alabel: labels[a] = alabel
        if blabel: labels[b] = blabel
        edges.append((a, b))
    nodes = list(dict.fromkeys(x for edge in edges for x in edge))
    if set(nodes) != set(labels): raise ValueError('Every node needs a label')
    rank = {x: 0 for x in nodes}
    for _ in nodes:
        for a, b in edges: rank[b] = max(rank[b], rank[a] + 1)
    if max(rank.values()) >= len(nodes): raise ValueError('Cycle in diagram')
    # Stack the graph by rank. The resulting SVG remains legible on narrow screens.
    groups = [[x for x in nodes if rank[x] == level] for level in range(max(rank.values()) + 1)]
    width, row_h, box_w, box_h = 620, 95, 260, 52
    positions = {}
    for row, group in enumerate(groups):
        for col, item in enumerate(group):
            positions[item] = (width / 2 if len(group) == 1 else width * (col + 1) / (len(group) + 1), 40 + row * row_h)
    height = 40 + len(groups) * row_h
    svg = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{escape("; ".join(labels[a] + " leads to " + labels[b] for a,b in edges), quote=True)}">']
    svg.append('<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#315962"/></marker></defs>')
    for a,b in edges:
        x1,y1=positions[a];x2,y2=positions[b]
        svg.append(f'<path d="M{x1},{y1+box_h/2} L{x2},{y2-box_h/2}" fill="none" stroke="#315962" stroke-width="2" marker-end="url(#arrow)"/>')
    for item in nodes:
        x,y=positions[item]
        svg.append(f'<rect x="{x-box_w/2}" y="{y-box_h/2}" width="{box_w}" height="{box_h}" rx="8" fill="#e5f3f1" stroke="#315962"/><text x="{x}" y="{y+5}" text-anchor="middle" font-size="15" fill="#172c36">{escape(labels[item])}</text>')
    svg.append('</svg>')
    return '<figure class="diagram">' + ''.join(svg) + '<details><summary>View Mermaid source</summary><pre><code>' + escape(source) + '</code></pre></details></figure>'

def render(source):
    lines = source.splitlines(); out = []; headings = []; i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip(): i += 1; continue
        if line.startswith('```'):
            kind = line[3:].strip(); i += 1; code = []
            while i < len(lines) and lines[i] != '```': code.append(lines[i]); i += 1
            if i == len(lines): raise ValueError('Unclosed code fence')
            out.append(diagram('\n'.join(code)) if kind == 'mermaid' else '<pre><code>' + escape('\n'.join(code)) + '</code></pre>')
        elif re.match(r'^#{1,3} ', line):
            level = len(line) - len(line.lstrip('#')); title = line[level+1:]; ident = slug(title)
            out.append(f'<h{level} id="{ident}">{inline(title)}</h{level}>')
            if level == 2: headings.append((ident,title))
        elif line.startswith('|'):
            rows = []
            while i < len(lines) and lines[i].startswith('|'):
                cells = [c.strip() for c in lines[i].strip('|').split('|')]
                if not all(set(c) <= set(' -:') for c in cells): rows.append(cells)
                i += 1
            if rows:
                out.append('<div class="table-wrap"><table><thead><tr>' + ''.join('<th scope="col">'+inline(c)+'</th>' for c in rows[0]) + '</tr></thead><tbody>')
                for row in rows[1:]: out.append('<tr>' + ''.join('<td>'+inline(c)+'</td>' for c in row) + '</tr>')
                out.append('</tbody></table></div>')
            continue
        elif re.match(r'^(?:\d+\. |- )', line):
            ordered = bool(re.match(r'^\d+\. ', line)); tag = 'ol' if ordered else 'ul'; items=[]
            pattern = r'^\d+\. ' if ordered else r'^- '
            while i < len(lines) and re.match(pattern, lines[i]):
                items.append('<li>' + inline(re.sub(pattern, '', lines[i])) + '</li>'); i += 1
            out.append('<'+tag+'>' + ''.join(items) + '</'+tag+'>'); continue
        else:
            para = [line]; i += 1
            while i < len(lines) and lines[i].strip() and not re.match(r'^(#|\||```|- |\d+\. )', lines[i]): para.append(lines[i]); i += 1
            out.append('<p>' + inline(' '.join(para)) + '</p>'); continue
        i += 1
    return '\n'.join(out), headings

def page(src, dest, title):
    body, headings = render((DOCS/src).read_text(encoding='utf-8'))
    contents = '<details class="contents"><summary>On this page</summary><ul>' + ''.join(f'<li><a href="#{ident}">{inline(label)}</a></li>' for ident,label in headings) + '</ul></details>'
    document = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+escape(title)+'</title><link rel="stylesheet" href="style.css"></head><body><nav><a href="./">Home</a><a href="results.html">Results</a><a href="learning.html" aria-current="page">How it was built</a></nav><main>'+contents+body+'</main></body></html>'
    (DOCS/dest).write_text(document, encoding='utf-8')

page('learning-pathway.md','learning.html','How it was built | Ottawa load')
page('glossary.md','glossary.html','Glossary | Ottawa load')
