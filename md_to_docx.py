"""
Create fsQCA_Application_Paper.docx from the markdown file using only stdlib (zipfile + OOXML).
No pandoc or python-docx required.
"""
import re
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

def escape_xml(text):
    return escape(text) if text else ""

def md_to_docx_body(md_path):
    """Parse markdown and return list of (style, runs) for body. style: 'title', 'heading1', 'heading2', 'normal', 'list'."""
    text = Path(md_path).read_text(encoding="utf-8")
    body = []
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        # Title (first # line)
        if stripped.startswith("# ") and not body:
            body.append(("title", [stripped[2:].strip()]))
            i += 1
            continue
        # ## Heading 1 (section)
        if stripped.startswith("## "):
            body.append(("heading1", [stripped[3:].strip()]))
            i += 1
            continue
        # ### Heading 2
        if stripped.startswith("### "):
            body.append(("heading2", [stripped[4:].strip()]))
            i += 1
            continue
        # Horizontal rule -> skip
        if stripped in ("---", "***", "___"):
            i += 1
            continue
        # Bullet list
        if stripped.startswith("- ") or stripped.startswith("* "):
            content = stripped[2:].strip()
            # strip **bold** to plain for simplicity
            content = re.sub(r"\*\*([^*]+)\*\*", r"\1", content)
            content = re.sub(r"\*([^*]+)\*", r"\1", content)
            body.append(("list", [content]))
            i += 1
            continue
        # Empty line -> empty paragraph
        if not stripped:
            body.append(("normal", []))
            i += 1
            continue
        # Normal paragraph: join until empty line or next heading/list
        para_lines = [stripped]
        j = i + 1
        while j < len(lines):
            next_line = lines[j]
            next_stripped = next_line.strip()
            if not next_stripped or next_stripped.startswith("#") or next_stripped.startswith("- ") or next_stripped.startswith("* "):
                break
            para_lines.append(next_stripped)
            j += 1
        i = j
        para_text = " ".join(para_lines)
        para_text = re.sub(r"\*\*([^*]+)\*\*", r"\1", para_text)
        para_text = re.sub(r"\*([^*]+)\*", r"\1", para_text)
        body.append(("normal", [para_text]))
    return body

def make_paragraph(style, runs, ns):
    """One w:p with optional pStyle and one or more w:r/w:t."""
    w = ns.get("w", "http://schemas.openxmlformats.org/wordprocessingml/2006/main")
    p_style = ""
    if style == "title":
        p_style = f'<w:pPr><w:pStyle w:val="Title"/><w:jc w:val="center"/></w:pPr>'
    elif style == "heading1":
        p_style = f'<w:pPr><w:pStyle w:val="Heading1"/></w:pPr>'
    elif style == "heading2":
        p_style = f'<w:pPr><w:pStyle w:val="Heading2"/></w:pPr>'
    elif style == "list":
        p_style = f'<w:pPr><w:pStyle w:val="ListParagraph"/><w:ind w:left="720"/></w:pPr>'
    else:
        p_style = f'<w:pPr><w:pStyle w:val="Normal"/></w:pPr>'
    run_xml = ""
    for run_text in runs:
        if run_text:
            run_xml += f'<w:r><w:t xml:space="preserve">{escape_xml(run_text)}</w:t></w:r>'
    if not run_xml and style == "normal":
        run_xml = '<w:r></w:r>'
    return f"<w:p>{p_style}{run_xml}</w:p>"

def build_document_xml(body_items):
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    paras = []
    for style, runs in body_items:
        paras.append(make_paragraph(style, runs, ns))
    body_content = "\n".join("    " + p for p in paras)
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
{body_content}
    <w:sectPr><w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440"/></w:sectPr>
  </w:body>
</w:document>"""

def write_docx(md_path, docx_path):
    body = md_to_docx_body(md_path)
    doc_xml = build_document_xml(body)
    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
</Types>"""
    rels_root = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
</Relationships>"""
    rels_doc = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
</Relationships>"""
    styles = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/><w:sz w:val="22"/></w:rPr></w:rPrDefault></w:docDefaults>
  <w:style w:type="paragraph" w:styleId="Normal" w:default="1"><w:name w:val="Normal"/><w:qFormat/></w:style>
  <w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:rPr><w:b/><w:sz w:val="32"/></w:rPr></w:style>
  <w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="Heading 1"/><w:rPr><w:b/><w:sz w:val="28"/></w:rPr><w:qFormat/></w:style>
  <w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="Heading 2"/><w:rPr><w:b/><w:sz w:val="24"/></w:rPr><w:qFormat/></w:style>
  <w:style w:type="paragraph" w:styleId="ListParagraph"><w:name w:val="List Paragraph"/><w:qFormat/></w:style>
</w:styles>"""
    core = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"/>\n"""
    app = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"/>\n"""
    # [Content_Types].xml needs Override for app.xml
    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
  <Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
</Types>"""

    with zipfile.ZipFile(docx_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels_root)
        zf.writestr("word/_rels/document.xml.rels", rels_doc)
        zf.writestr("word/document.xml", doc_xml)
        zf.writestr("word/styles.xml", styles)
        zf.writestr("docProps/core.xml", core)
        zf.writestr("docProps/app.xml", app)

if __name__ == "__main__":
    base = Path(__file__).parent
    md_path = base / "fsQCA_Application_Paper.md"
    docx_path = base / "fsQCA_Application_Paper.docx"
    write_docx(md_path, docx_path)
    print("Written:", docx_path)
