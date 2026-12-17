#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Gera o PDF do Prefácio reestruturado a partir do Markdown.
Converte Markdown -> HTML -> PDF (via xhtml2pdf, pura Python).
"""

import markdown
from xhtml2pdf import pisa
import re
import os

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

import glob

DEJAJU_REGULAR = None
DEJAJU_BOLD = None
DEJAJU_OBLIQUE = None
DEJAJU_BOLD_OBLIQUE = None
DEJAJU_MONO = None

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

for fname, alias in [(DEJAJU_REGULAR, 'DejaVuSans'), (DEJAJU_BOLD, 'DejaVuSans-Bold'),
                      (DEJAJU_OBLIQUE, 'DejaVuSans-Oblique'), (DEJAJU_BOLD_OBLIQUE, 'DejaVuSans-BoldOblique'),
                      (DEJAJU_MONO, 'DejaVuSansMono')]:
    if fname and os.path.isfile(fname):
        try:
            pdfmetrics.registerFont(TTFont(alias, fname))
        except Exception as e:
            print(f"Nao conseguiu registrar fonte {alias} de {fname}: {e}")

MD_PATH = "capitulos_reestruturados/prefacio_reestruturado.md"
HTML_PATH = "capitulos_reestruturados/prefacio_reestruturado.html"
PDF_PATH = "capitulos_reestruturados/prefacio.pdf"

CSS = """
@page {
    size: A4;
    margin: 2cm 2cm 2.5cm 2cm;
    @bottom-center {
        content: "Prefacio — Do Zero a Producao: Engenharia de LLMs — Pagina " counter(page) " de " counter(pages);
        font-family: 'DejaVuSans', sans-serif;
        font-size: 8pt;
    }
}
body {
    font-family: 'DejaVuSans', sans-serif;
    font-size: 10pt;
    line-height: 1.5;
}
h1 { font-family: 'DejaVuSans-Bold', sans-serif; font-size: 18pt; }
h2 { font-family: 'DejaVuSans-Bold', sans-serif; font-size: 14pt; }
h3 { font-family: 'DejaVuSans-Bold', sans-serif; font-size: 12pt; }
p { margin: 0.5em 0; }
table { border-collapse: collapse; width: 100%; margin: 1em 0; }
th, td { border: 1px solid #ccc; padding: 0.5em; text-align: left; }
th { background: #f0f0f0; }
pre { background: #f5f5f5; padding: 0.5em; font-family: 'DejaVuSansMono', monospace; font-size: 8.5pt; }
div.explicacao {
    font-size: 8pt;
    font-style: italic;
    border-left: 3px solid #007acc;
    padding: 0.5em 1em;
    margin: 1em 0;
    background: #f0f8ff;
}
blockquote { font-style: italic; color: #555; margin: 1em 0; }
"""

def convert_md_to_html(md_path):
    with open(md_path, 'r', encoding='utf-8') as f:
        md_content = f.read()

    if md_content.startswith('---\n'):
        end_idx = md_content.find('\n---', 4)
        if end_idx != -1:
            md_content = md_content[end_idx+4:]

    html = markdown.markdown(md_content, extensions=['extra', 'codehilite', 'tables'])

    full_html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Prefacio — Do Zero a Producao: Engenharia de LLMs</title>
    <style>{CSS}</style>
</head>
<body>
{html}
</body>
</html>"""

    with open(HTML_PATH, 'w', encoding='utf-8') as f:
        f.write(full_html)

    return full_html

def convert_html_to_pdf(html_path, pdf_path):
    with open(html_path, 'r', encoding='utf-8') as f:
        html = f.read()

    with open(pdf_path, 'wb') as f:
        pisa_status = pisa.CreatePDF(html, dest=f)

    return pisa_status.err

if __name__ == '__main__':
    print(f"Convertendo {MD_PATH} para HTML...")
    html = convert_md_to_html(MD_PATH)
    print(f"HTML salvo em {HTML_PATH}")

    print(f"Convertendo HTML para PDF...")
    err = convert_html_to_pdf(HTML_PATH, PDF_PATH)

    if err:
        print(f"ERRO ao gerar PDF: {err}")
    else:
        print(f"PDF gerado com sucesso: {PDF_PATH}")
        import os
        size = os.path.getsize(PDF_PATH)
        print(f"Tamanho: {size / 1024:.1f} KB")