"""Build the publication blog and an offline, single-file HTML edition."""
from pathlib import Path
import base64
import html
import io
import json
import keyword
import re
import tokenize

ROOT = Path(__file__).resolve().parent
BLOCKS = json.loads((ROOT / 'article.json').read_text(encoding='utf-8'))
COLAB = 'https://colab.research.google.com/github/harishbalasub/squared1-eval/blob/main/publication/colab/Graph_JEPA_MimicGen.ipynb'
REPO = 'https://github.com/harishbalasub/squared1-eval'
SECTION_IDS = ['overview', 'context', 'setup', 'methods', 'forecasting', 'results', 'future', 'colab', 'conclusion', 'references']
esc = html.escape
REFERENCE_TERMS = {
    'MimicGen': 1, 'DexMimicGen': 2, 'BC-RNN': 3, 'robomimic': 3,
    'JEPA': 4, 'SVReg': 4, 'Diffusion Policy': 5, 'ActionFlow': 6,
    'Live Imitation': 7, 'Play2Perfect': 8, 'π0': 9,
    'VectorNet': 11, 'ConceptGraphs': 12, 'RoboEXP': 13, 'Dex-S0': 15,
}
TERM_REFERENCES = {term.casefold(): number for term, number in REFERENCE_TERMS.items()}
TERM_PATTERN = r'(?<!\w)(?:' + '|'.join(re.escape(term) for term in sorted(REFERENCE_TERMS, key=len, reverse=True)) + r')(?!\w)'
linked_terms = set()

def prose(text, *, seen_terms=None):
    # Link first mentions to the article's reference list, including offline copies.
    seen = linked_terms if seen_terms is None else seen_terms
    pattern = r'https?://[^\s]+|\[\d+(?:,\s*\d+)*\]|' + TERM_PATTERN
    parts, end = [], 0
    for match in re.finditer(pattern, text, flags=re.IGNORECASE):
        parts.append(esc(text[end:match.start()]))
        value = match[0]
        if value.startswith('http'):
            url = value.rstrip('.')
            label = url.removeprefix('https://').removeprefix('http://')
            parts.append(f'<a href="{esc(url)}">{esc(label)}</a>' + ('.' if value.endswith('.') else ''))
        elif value.startswith('['):
            numbers = re.findall(r'\d+', value)
            if len(numbers) == 1:
                parts.append(f'<a class="citation" href="#ref-{numbers[0]}">{esc(value)}</a>')
            else:
                links = ', '.join(f'<a href="#ref-{number}">{number}</a>' for number in numbers)
                parts.append(f'<span class="citation">[{links}]</span>')
        else:
            key = value.casefold()
            if key in seen:
                parts.append(esc(value))
            else:
                number = TERM_REFERENCES[key]
                parts.append(f'<a class="reference-term" href="#ref-{number}" title="Reference {number}">{esc(value)}</a>')
                following = re.match(r'\s*\[(\d+(?:,\s*\d+)*)\]', text[match.end():])
                cited_numbers = re.findall(r'\d+', following[1]) if following else []
                if str(number) not in cited_numbers:
                    parts.append(f' <a class="citation" href="#ref-{number}">[{number}]</a>')
                seen.add(key)
        end = match.end()
    parts.append(esc(text[end:]))
    return ''.join(parts).replace('\n', '<br>')

def code_html(source):
    lines = source.splitlines(keepends=True)
    offsets, total = [], 0
    for line in lines:
        offsets.append(total)
        total += len(line)
    offsets.append(total)
    output, cursor = [], 0
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type in (tokenize.ENDMARKER, tokenize.ENCODING):
            continue
        start = offsets[token.start[0]-1] + token.start[1]
        end = offsets[token.end[0]-1] + token.end[1]
        if end <= start:
            continue
        output.append(esc(source[cursor:start]))
        style = None
        if token.type == tokenize.COMMENT:
            style = 'comment'
        elif token.type == tokenize.STRING:
            style = 'string'
        elif token.type == tokenize.NUMBER:
            style = 'number'
        elif token.type == tokenize.NAME and keyword.iskeyword(token.string):
            style = 'keyword'
        value = esc(source[start:end])
        output.append(f'<span class="{style}">{value}</span>' if style else value)
        cursor = end
    output.append(esc(source[cursor:]))
    return ''.join(output)

def table_html(block, section, number):
    headers = block['headers']
    comparison = len(headers) == 5 and '\n' in headers[1]
    label = ('Imitation policy success by scene set' if 'BC-RNN' in headers[1] else 'Latent planning success by scene set') if comparison else {
        'context': 'Graph applications in robotics',
        'forecasting': 'Forecasting position error in centimeters',
        'results': 'Evaluation scene sets',
        'future': 'Research directions for Square D1',
    }.get(section, 'Experiment comparison')
    output = [f'<div class="table-scroll" role="region" aria-label="{label}" tabindex="0"><table class="{"comparison" if comparison else "data-table"}">', f'<caption class="sr-only">{label}</caption><thead>']
    if comparison:
        model_a, metric_a = headers[1].split('\n', 1)
        model_b, metric_b = headers[3].split('\n', 1)
        output.append(f'<tr><th scope="col" rowspan="2">Scene set</th><th scope="colgroup" colspan="2">{esc(model_a)}</th><th scope="colgroup" colspan="2" class="model-divider">{esc(model_b)}</th></tr>')
        output.append('<tr>')
        for i, value in enumerate(headers[1:]):
            divider = ' class="model-divider"' if i == 2 else ''
            output.append(f'<th scope="col"{divider}>{esc(value.split(chr(10), 1)[1])}</th>')
        output.append('</tr>')
    else:
        output.append('<tr>' + ''.join(f'<th scope="col">{esc(str(h))}</th>' for h in headers) + '</tr>')
    output.append('</thead><tbody>')
    for row in block['rows']:
        aggregate = row[0] == 'All sets'
        output.append('<tr class="aggregate">' if aggregate else '<tr>')
        for i, value in enumerate(row):
            tag = 'th' if i == 0 else 'td'
            attrs = ' scope="row"' if i == 0 else ''
            if comparison and i == 3:
                attrs += ' class="model-divider"'
            output.append(f'<{tag}{attrs}>{prose(str(value))}</{tag}>')
        output.append('</tr>')
    output.append('</tbody></table></div>')
    return '\n'.join(output)

title = BLOCKS[0]['text']
subtitle = BLOCKS[1]['text']
byline = BLOCKS[2]['text'].split('\n')[0]
output = [f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="description" content="A CS224W study of graph-based motion forecasting, temporal imitation policies, and latent planning for robotic assembly on MimicGen Square.">
<meta name="theme-color" content="#153e47">
<title>{esc(title)} · CS224W</title>
<link rel="stylesheet" href="article.css">
</head>
<body>
<a class="skip-link" href="#main">Skip to article</a>
<header class="hero" id="top">
<div class="header-inner">
<p class="eyebrow">CS224W · MACHINE LEARNING WITH GRAPHS · DECEMBER 2026</p>
<h1>{esc(title)}</h1>
<p class="subtitle">{prose(subtitle, seen_terms=set())}</p>
<p class="byline"><em>{esc(byline)}</em></p>
<nav aria-label="Article navigation">
<a href="#setup">Setup</a><a href="#methods">Architectures</a><a href="#forecasting">Forecasting</a><a href="#results">Policy results</a><a href="#colab">Code &amp; Colab</a><a href="#references">References</a>
</nav>
</div>
</header>
<main id="main">''']
section_index, table_number = 0, 0
section = None
for block in BLOCKS[3:]:
    kind, text = block['kind'], block.get('text', '')
    if kind == 'heading':
        level = block['level'] + 1
        if level == 2:
            if section is not None:
                output.append('</section>')
            section = SECTION_IDS[section_index]
            section_index += 1
            output.append(f'<section id="{section}" aria-labelledby="{section}-title">')
            output.append(f'<h2 id="{section}-title">{esc(text)}</h2>')
        else:
            output.append(f'<h{level}>{esc(text)}</h{level}>')
    elif kind == 'paragraph':
        cls = ' class="table-note"' if text.startswith('Table 1.') else ''
        output.append(f'<p{cls}>{prose(text)}</p>')
    elif kind == 'figure':
        output.append(f'<figure><img src="{esc(block["path"])}" alt="{esc(block["caption"])}" loading="lazy" decoding="async"><figcaption>{prose(block["caption"])}</figcaption></figure>')
    elif kind == 'table':
        table_number += 1
        output.append(table_html(block, section, table_number))
    elif kind == 'equation':
        equation_class = 'equation compact' if block.get('compact') else 'equation'
        output.append(f'<h4>{esc(block["title"])}</h4><div class="{equation_class}" role="group" aria-label="{esc(block["title"])}"><img src="{esc(block["math_svg"])}" alt="{esc(block["text"])}"></div><p class="equation-notes">{prose(block["notes"])}</p>')
    elif kind == 'code':
        output.append(f'<div class="code-block"><div class="code-caption"><span>{esc(block["title"])}</span><span class="language">Python</span></div><pre tabindex="0"><code>{code_html(text)}</code></pre></div>')
    elif kind == 'panel':
        label, sep, body = text.partition('. ')
        output.append(f'<aside><strong>{esc(label)}.</strong> {prose(body)}</aside>')
    elif kind == 'colab_link':
        output.append(f'<div class="actions"><a class="button primary" href="{COLAB}">Open the companion Colab <span aria-hidden="true">↗</span></a><a class="button" href="{REPO}">View source on GitHub <span aria-hidden="true">↗</span></a></div>')
    elif kind == 'reference':
        number = re.match(r'\[(\d+)\]', text)[1]
        output.append(f'<p class="reference" id="ref-{number}">{esc(text)} <a href="{esc(block["url"])}">Source ↗</a></p>')
    elif kind != 'pagebreak':
        raise ValueError(f'Unknown block: {kind}')
output.append('</section></main><footer><p>CS224W · Stanford University · December 2026</p><a href="#top">Back to top ↑</a></footer></body></html>')
article = '\n'.join(output)
(ROOT / 'article.html').write_text(article, encoding='utf-8')
standalone = article.replace('<link rel="stylesheet" href="article.css">', '<style>\n' + (ROOT / 'article.css').read_text(encoding='utf-8') + '\n</style>')
def embed(match):
    path = ROOT / match[1]
    mime = 'image/svg+xml' if path.suffix == '.svg' else 'image/png'
    return 'src="data:' + mime + ';base64,' + base64.b64encode(path.read_bytes()).decode() + '"'
standalone = re.sub(r'src="(assets/[^"<>]+)"', embed, standalone)
(ROOT / 'Graph_Learning_for_Robotic_Assembly.html').write_text(standalone, encoding='utf-8')

blog_root = ROOT.parent / 'blog'
(blog_root / 'Graph_Learning_for_Robotic_Assembly.html').write_text(standalone, encoding='utf-8')
blog_article = article.replace('src="assets/', 'src="../google-docs/assets/')
for filename in ('article.html', 'index.html', 'medium.html'):
    (blog_root / filename).write_text(blog_article, encoding='utf-8')

print(f'Built article HTML, standalone HTML, and blog mirrors: {section_index} sections, {table_number} tables.')
