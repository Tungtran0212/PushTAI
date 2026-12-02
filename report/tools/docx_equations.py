"""Turn the LaTeX code blocks of a Claude Docs .docx export into native Word equations (OMML).

usage: python docx_equations.py <export.json or .docx> <out.docx>
"""
import base64
import json
import os
import subprocess
import sys
import tempfile
import zipfile

import pypandoc
from lxml import etree

W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
M = 'http://schemas.openxmlformats.org/officeDocument/2006/math'
NS = {'w': W, 'm': M}

src, out = sys.argv[1], sys.argv[2]
if src.endswith('.json') or src.endswith('.txt'):
    data = json.load(open(src, encoding='utf-8'))['data']
    raw = base64.b64decode(data['bytes_b64'])
    print('export:', data['name'], data['bytes'], 'bytes')
else:
    raw = open(src, 'rb').read()

with zipfile.ZipFile(__import__('io').BytesIO(raw)) as z:
    parts = {n: z.read(n) for n in z.namelist()}
doc = etree.fromstring(parts['word/document.xml'])

# 1) paragraphs that are LaTeX code blocks (the export marks them with a bookmark bongo_lang_latex_N)
paras = [p for p in doc.iter(f'{{{W}}}p')
         if p.xpath('./w:bookmarkStart[starts-with(@w:name, "bongo_lang_latex")]', namespaces=NS)]
formulas = [' '.join(t.text or '' for t in p.iter(f'{{{W}}}t')).strip() for p in paras]
print(len(formulas), 'LaTeX blocks')
left = [p for p in doc.iter(f'{{{W}}}p')
        if p.xpath('./w:bookmarkStart[starts-with(@w:name, "bongo_lang_mermaid")]', namespaces=NS)]
print(len(left), 'mermaid blocks (should be 0)')

# 2) pandoc: LaTeX -> OMML, all formulas in one call
with tempfile.TemporaryDirectory() as tmp:
    md = os.path.join(tmp, 'eq.md')
    dx = os.path.join(tmp, 'eq.docx')
    open(md, 'w', encoding='utf-8').write('\n\n'.join(f'$${f}$$' for f in formulas))
    pypandoc.convert_file(md, 'docx', outputfile=dx)
    with zipfile.ZipFile(dx) as z:
        maths = etree.fromstring(z.read('word/document.xml')).xpath('//m:oMathPara', namespaces=NS)
assert len(maths) == len(formulas), (len(maths), len(formulas))

# 3) replace each code paragraph by its equation (paragraph style back to normal)
for p, m in zip(paras, maths):
    for child in list(p):
        p.remove(child)
    p.append(m)

parts['word/document.xml'] = etree.tostring(doc, xml_declaration=True, encoding='UTF-8', standalone=True)
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for name, blob in parts.items():
        z.writestr(name, blob)
print('wrote', out)
for f in formulas:
    print('  ', f[:90])
