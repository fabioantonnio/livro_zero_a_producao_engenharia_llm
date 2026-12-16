#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Gera o PDF do Capítulo 1 reestruturado a partir do Markdown.
Converte Markdown -> HTML -> PDF (via xhtml2pdf, pura Python).
Remove frontmatter YAML, substitui emojis por texto e registra fonte Unicode.
"""

import markdown
from xhtml2pdf import pisa
import re
import os
from io import BytesIO

# Registrar fonte DejaVu Sans (Unicode amplo) para simbolos e acentos
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

import glob

DEJAJU_REGULAR = None
DEJAJU_BOLD = None
DEJAJU_OBLIQUE = None
DEJAJU_BOLD_OBLIQUE = None
DEJAJU_MONO = None

# Procurar fontes DejaVu no sistema Windows
font_search_roots = [
    os.path.expanduser(r'~\AppData\Local\Microsoft\Windows\Fonts'),
    r'C:\Windows\Fonts',
]

for root in font_search_roots:
    if not os.path.isdir(root):
        continue
    for f in glob.glob(os.path.join(root, '*.ttf')):
        name = os.path.basename(f).lower()
        if 'dejavusans' in name and 'bold' not in name and 'oblique' not in name and 'mono' not in name:
            if DEJAJU_REGULAR is None:
                DEJAJU_REGULAR = f
        elif 'dejavusansbold' in name and 'oblique' not in name:
            if DEJAJU_BOLD is None:
                DEJAJU_BOLD = f
        elif 'dejavusansoblique' in name and 'bold' not in name:
            if DEJAJU_OBLIQUE is None:
                DEJAJU_OBLIQUE = f
        elif 'dejavusansboldoblique' in name:
            if DEJAJU_BOLD_OBLIQUE is None:
                DEJAJU_BOLD_OBLIQUE = f
        elif 'dejavusansmono' in name and 'bold' not in name and 'oblique' not in name:
            if DEJAJU_MONO is None:
                DEJAJU_MONO = f

# Fallback: usar Helvetica se nao encontrar DejaVu
if DEJAJU_REGULAR is None:
    DEJAJU_REGULAR = 'Helvetica'
if DEJAJU_BOLD is None:
    DEJAJU_BOLD = 'Helvetica-Bold'
if DEJAJU_OBLIQUE is None:
    DEJAJU_OBLIQUE = 'Helvetica-Oblique'
if DEJAJU_BOLD_OBLIQUE is None:
    DEJAJU_BOLD_OBLIQUE = 'Helvetica-BoldOblique'
if DEJAJU_MONO is None:
    DEJAJU_MONO = 'Courier'

# Registrar fontes TTF se existirem
for fname, alias in [(DEJAJU_REGULAR, 'DejaVuSans'), (DEJAJU_BOLD, 'DejaVuSans-Bold'),
                      (DEJAJU_OBLIQUE, 'DejaVuSans-Oblique'), (DEJAJU_BOLD_OBLIQUE, 'DejaVuSans-BoldOblique'),
                      (DEJAJU_MONO, 'DejaVuSansMono')]:
    if fname and os.path.isfile(fname):
        try:
            pdfmetrics.registerFont(TTFont(alias, fname))
        except Exception as e:
            print(f"Nao conseguiu registrar fonte {alias} de {fname}: {e}")

MD_PATH = "capitulos_reestruturados/cap01_reestruturado.md"
HTML_PATH = "capitulos_reestruturados/cap01_reestruturado.html"
PDF_PATH = "capitulos_reestruturados/cap01_o_que_e_ia.pdf"

CSS = """
@page {
    size: A4;
    margin: 2cm 2cm 2.5cm 2cm;
    @bottom-center {
        content: "Capítulo 1 — O que é Inteligência Artificial? — Página " counter(page) " de " counter(pages);
        font-family: 'DejaVuSans', sans-serif;
        font-size: 8pt;
        color: #666;
    }
}

body {
    font-family: 'DejaVuSans', sans-serif;
    font-size: 10.5pt;
    line-height: 1.6;
    color: #222;
}

h1 {
    font-size: 22pt;
    color: #1a3a5c;
    border-bottom: 3px solid #1a3a5c;
    padding-bottom: 0.5em;
    margin-top: 0.5em;
}

h2 {
    font-size: 16pt;
    color: #2c5f8a;
    margin-top: 1.5em;
    border-left: 5px solid #2c5f8a;
    padding-left: 0.5em;
}

h3 {
    font-size: 13pt;
    color: #3a7ca5;
    margin-top: 1.2em;
}

h4 {
    font-size: 11pt;
    color: #1a3a5c;
    margin-top: 1em;
}

p {
    margin: 0.6em 0;
    text-align: justify;
}

table {
    width: 100%;
    margin: 0.8em 0;
    font-size: 9.5pt;
}

th, td {
    border: 1px solid #bbb;
    padding: 0.5em 0.7em;
    text-align: left;
    vertical-align: top;
}

th {
    background-color: #eaf2f8;
    color: #1a3a5c;
    font-weight: bold;
}

tr:nth-child(even) {
    background-color: #f5f8fb;
}

pre {
    background-color: #f4f4f4;
    border: 1px solid #ddd;
    border-left: 4px solid #2c5f8a;
    padding: 0.8em;
    font-family: 'DejaVuSansMono', monospace;
    font-size: 8.5pt;
    margin: 0.8em 0;
    white-space: pre-wrap;
    word-wrap: break-word;
}

code {
    font-family: 'DejaVuSansMono', monospace;
    font-size: 9pt;
    background-color: #f0f0f0;
    padding: 0.1em 0.3em;
    border-radius: 3px;
}

/* Retangulos explicativos (blockquote) - fonte menor e itálico */
blockquote {
    border-left: 5px solid #2c5f8a;
    background-color: #eaf2f8;
    padding: 0.7em 1em;
    margin: 0.9em 0;
    font-style: italic;
    border-radius: 0 5px 5px 0;
    font-size: 9pt;
    line-height: 1.5;
}

blockquote p {
    margin: 0.3em 0;
    font-size: 9pt;
    font-style: italic;
}

/* Explicacoes numeradas (div.explicacao) - fonte menor que o texto geral */
div.explicacao {
    font-size: 9pt;
    line-height: 1.5;
    margin: 0.6em 0;
}

div.explicacao sup {
    font-size: 8pt;
    color: #2c5f8a;
    font-weight: bold;
}

div.explicacao p {
    margin: 0.3em 0;
    font-size: 9pt;
}

blockquote > strong {
    color: #1a3a5c;
}

/* Retangulo de aviso */
blockquote p:has(strong:contains("Erro Comum")),
blockquote p:has(strong:contains("Aviso")) {
    border-left-color: #d35400;
    background-color: #fdf2e9;
    font-style: normal;
}

/* Retangulo de dica */
blockquote p:has(strong:contains("Na Prática")) {
    border-left-color: #27ae60;
    background-color: #e9f7ef;
    font-style: normal;
}

/* Retangulo de atividade */
blockquote p:has(strong:contains("Atividade")) {
    border-left-color: #8e44ad;
    background-color: #f4ecf7;
    font-style: normal;
}

/* Nota de rodapé (se houver alguma remanescente) */
.footnote {
    font-size: 8pt;
    color: #555;
    border-top: 1px solid #ccc;
    margin-top: 1.5em;
    padding-top: 0.5em;
}

.footnote p {
    margin: 0.3em 0;
    text-align: left;
}

figure {
    margin: 1em 0;
    text-align: center;
}

figure pre {
    background: white;
    border: none;
    padding: 0;
}

figcaption {
    font-size: 8.5pt;
    color: #666;
    font-style: italic;
    margin-top: 0.3em;
}

.frontmatter {
    font-size: 9pt;
    color: #666;
    border-bottom: 1px solid #ccc;
    padding-bottom: 0.5em;
    margin-bottom: 1.5em;
}
"""

# Mapeamento de emojis para texto
EMOJI_MAP = {
    '💡': '[DICA]',
    '⚠️': '[AVISO]',
    '✅': '[OK]',
    '🎯': '[ATIVIDADE]',
    '📦': '[CAIXA]',
    '🟢': '[NIVEL VERDE]',
    '🟡': '[NIVEL AMARELO]',
    '🔴': '[NIVEL VERMELHO]',
    '🎒': '[PROXIMO]',
    '📄': '[DOC]',
    '📊': '[GRAFICO]',
    '📚': '[LIVRO]',
    '📦': '[CAIXA]',
    '💾': '[SALVO]',
    '🔄': '[PROCESSANDO]',
    '🔍': '[ANALISE]',
    '📝': '[PROMPT]',
    '📥': '[BAIXAR]',
    '📊': '[GRAFICO]',
    '📁': '[PASTA]',
}

# Mapeamento de símbolos unicode para alternativas
SYMBOL_MAP = {
    '⊃': 'contem',
    '→': 'para',
    '↔': 'troca',
    '⟳': 'ciclo',
    'π': 'pi',
    '≈': 'aprox',
    '≠': 'diferente de',
    '≥': 'maior ou igual a',
    '⊃': 'contem',
    '⋅': '.',
    'θ': 'teta',
}

def strip_frontmatter(text):
    """Remove o bloco YAML frontmatter entre --- no início do arquivo."""
    if text.startswith('---\n'):
        idx = text.find('\n---\n', 4)
        if idx != -1:
            return text[idx + 5:]
    return text

def replace_emojis_and_symbols(text):
    """Substitui emojis e símbolos por texto legível."""
    for emoji, replacement in EMOJI_MAP.items():
        text = text.replace(emoji, replacement)
    for symbol, replacement in SYMBOL_MAP.items():
        text = text.replace(symbol, replacement)
    return text

def md_to_html(md_text):
    html = markdown.markdown(
        md_text,
        extensions=[
            'markdown.extensions.extra',
            'markdown.extensions.codehilite',
            'markdown.extensions.tables',
            'markdown.extensions.toc',
            'markdown.extensions.sane_lists',
        ],
        extension_configs={
            'markdown.extensions.codehilite': {
                'css_class': 'highlight',
                'use_pygments': False,
            },
        },
    )
    return html

def process_footnotes(html):
    """Converte referências [1]: ... em notas de rodapé no HTML (se houver)."""
    footnote_pattern = re.compile(r'^\[(\d+)\]:\s*(.+)$', re.MULTILINE)
    footnotes = footnote_pattern.findall(html)
    html_clean = footnote_pattern.sub('', html)
    html_clean = re.sub(r'\n{3,}', '\n\n', html_clean)
    
    if footnotes:
        fn_html = '<div class="footnote"><h4>Notas de Rodapé</h4>'
        for num, text in footnotes:
            fn_html += f'<p><strong>[{num}]</strong> {text}</p>'
        fn_html += '</div>'
        html_clean += fn_html
    
    return html_clean

def main():
    with open(MD_PATH, 'r', encoding='utf-8') as f:
        md_text = f.read()
    
    # Remover frontmatter
    md_text = strip_frontmatter(md_text)
    # Substituir emojis e símbolos
    md_text = replace_emojis_and_symbols(md_text)
    
    html_body = md_to_html(md_text)
    html_body = process_footnotes(html_body)
    
    full_html = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
    <meta charset="utf-8">
    <title>Capítulo 1 — O que é Inteligência Artificial?</title>
    <style>{CSS}</style>
</head>
<body>
    {html_body}
</body>
</html>"""
    
    with open(HTML_PATH, 'w', encoding='utf-8') as f:
        f.write(full_html)
    
    print(f"HTML gerado: {HTML_PATH}")
    
    # Gerar PDF via xhtml2pdf
    with open(PDF_PATH, 'wb') as f:
        pisa_status = pisa.CreatePDF(
            src=full_html,
            dest=f,
            encoding='utf-8'
        )
    
    if pisa_status.err:
        print(f"AVISO: Houve {pisa_status.err} erros durante a geração do PDF.")
    
    print(f"PDF gerado: {PDF_PATH}")
    print(f"Tamanho: {os.path.getsize(PDF_PATH):,} bytes")

if __name__ == "__main__":
    main()