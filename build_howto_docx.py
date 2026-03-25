# build_howto_docx.py
# Generates fsQCA_How_To.docx: step-by-step guide from uploading files to viewing topography.
# Uses only Python stdlib (no python-docx). Single-column layout.

from pathlib import Path
import zipfile
from xml.sax.saxutils import escape

# --- Font sizes in half-points ---
SZ_TITLE = 44    # 22pt
SZ_HEADING1 = 28 # 14pt
SZ_HEADING2 = 24 # 12pt
SZ_BODY = 20     # 10pt

def esc(s):
    return escape(str(s)) if s else ""

# Single-column section
SECT_PR = """<w:sectPr>
      <w:pgSz w:w="12240" w:h="15840"/>
      <w:pgMar w:top="720" w:right="720" w:bottom="720" w:left="720" w:gutter="0"/>
      <w:docGrid w:linePitch="240"/>
    </w:sectPr>"""

def run_font(html_text, size, bold=False, italic=False):
    rpr = f"<w:rPr><w:rFonts w:ascii=\"Times New Roman\" w:hAnsi=\"Times New Roman\"/><w:sz w:val=\"{size}\"/>"
    if bold:
        rpr += "<w:b/>"
    if italic:
        rpr += "<w:i/>"
    rpr += "</w:rPr>"
    return f"<w:r>{rpr}<w:t xml:space=\"preserve\">{esc(html_text)}</w:t></w:r>"

def para(style, runs_list):
    ppr = "<w:pPr>"
    if style == "title":
        ppr += "<w:pStyle w:val=\"Title\"/><w:jc w:val=\"center\"/><w:spacing w:before=\"120\" w:after=\"180\"/>"
    elif style == "heading1":
        ppr += "<w:pStyle w:val=\"Heading1\"/><w:spacing w:before=\"240\" w:after=\"120\"/>"
    elif style == "heading2":
        ppr += "<w:pStyle w:val=\"Heading2\"/><w:spacing w:before=\"180\" w:after=\"60\"/>"
    elif style == "body":
        ppr += "<w:pStyle w:val=\"Normal\"/><w:spacing w:before=\"0\" w:after=\"100\"/>"
    elif style == "bullet":
        ppr += "<w:pStyle w:val=\"ListBullet\"/><w:ind w:left=\"720\" w:firstLine=\"0\"/><w:spacing w:before=\"0\" w:after=\"60\"/>"
    else:
        ppr += "<w:pStyle w:val=\"Normal\"/><w:spacing w:before=\"0\" w:after=\"100\"/>"
    ppr += "</w:pPr>"
    if isinstance(runs_list, str):
        runs_list = [(runs_list, SZ_BODY, False, False)]
    run_xml = "".join(run_font(t, sz, b, i) for (t, sz, b, i) in runs_list)
    return f"<w:p>{ppr}{run_xml}</w:p>"

# ---------- How-to content ----------
CONTENT = [
    ("title", "How to Use fsQCA"),
    ("body", "This guide walks you through the fsQCA application from uploading your data to viewing configurational topography. Use the top navigation (Home, 1. Data, 2. Variables, …) to move between steps. You can jump to any step at any time."),
    ("heading1", "Before you start"),
    ("body", "Requirements: Python 3.8+ and R 3.6+ with the QCA and jsonlite packages. If you received the software folder, install Python dependencies by opening a terminal in the fsQCA folder and running: pip install -r requirements.txt. For R, run once: Rscript engine/install_r_packages.R (or in R: install.packages(c(\"QCA\", \"jsonlite\"))."),
    ("body", "Optional portable setup: To avoid installing Python and R system-wide, use the tools folder. Run tools\\Setup runtimes.ps1 in PowerShell to get portable Python, then tools\\Copy R to tools.bat to copy R into the project. After that, double-click Start fsQCA.bat to launch."),
    ("body", "To start the app: Double-click Start fsQCA.bat, or from the fsQCA folder run python app.py. Open your browser to http://localhost:8050 (the launcher may open it for you after a short delay)."),
    ("heading1", "1. Home – Choose analysis mode"),
    ("body", "On the home page, choose one of:"),
    ("bullet", "Cross-sectional fsQCA – One dataset, one analysis. Use this for a single time point or a single sample."),
    ("bullet", "Categorical fsQCA – Multiple datasets, each tagged with a slice label (e.g. year, region, cohort). You upload one CSV per slice and run analyses per slice, then view aggregate and slice-by-slice results."),
    ("body", "Click the button for your choice to go to the Data step."),
    ("heading1", "2. Data – Upload your files"),
    ("heading2", "Cross-sectional"),
    ("bullet", "Click \"Upload CSV\" and select your data file. The file should contain your outcome and condition variables with membership scores (typically 0–1)."),
    ("bullet", "The file is saved in the project's data/ folder. A short preview is shown."),
    ("bullet", "If you have run analyses before, \"Resume a recent operation\" lets you pick a past run and open its results directly."),
    ("bullet", "Click \"Next: Select outcome & conditions\" when ready."),
    ("heading2", "Categorical (multi-slice)"),
    ("bullet", "Upload one CSV per slice. For each file, choose the slice label it represents (e.g. 2015, 2016 for years, or region names)."),
    ("bullet", "You can optionally give the analysis a name (e.g. \"Salary model 2015–2019\")."),
    ("bullet", "When all slices are added, click \"Next: Select outcome & conditions\"."),
    ("heading1", "3. Variables – Outcome and conditions"),
    ("bullet", "Outcome: Select the single variable that is your outcome (e.g. HIGH_GROWTH)."),
    ("bullet", "Conditions: Select one or more causal condition variables (multi-select)."),
    ("bullet", "Negated conditions: Optionally check which conditions should be analysed as negated (~X = 1 − X)."),
    ("bullet", "Negate outcome: Optionally analyse ~Y instead of Y."),
    ("body", "Click \"Next: Build truth table\" to save the model and go to the Truth table step."),
    ("heading1", "4. Truth table"),
    ("body", "When you open this page, the app builds the truth table using your outcome and conditions. Each row is a configuration; columns show consistency, frequency (n), PRI, and the OUT code (1, 0, or ?)."),
    ("body", "Review the table. Rows in bold typically indicate configurations that meet your (later) inclusion thresholds. Click \"Next: Set parameters\" to continue."),
    ("heading1", "5. Parameters"),
    ("bullet", "Consistency threshold (incl.cut): Minimum consistency for a row to be coded as positive (e.g. 0.8 or 0.9)."),
    ("bullet", "Frequency threshold (n.cut): Minimum number of cases per configuration (e.g. 1 or 2)."),
    ("bullet", "PRI cutoff: Optional; can be used to exclude inconsistent rows."),
    ("bullet", "Include logical remainders: Check to allow counterfactual configurations in minimization (needed for parsimonious and intermediate solutions)."),
    ("bullet", "Solution type: Choose All (complex, parsimonious, intermediate), or only one of them."),
    ("body", "For intermediate solution you can optionally set directional expectations. Click \"Next: Run analysis\"."),
    ("heading1", "6. Run – Execute analysis"),
    ("bullet", "Click \"Execute analysis\". The app creates a new run folder (under runs/) with a timestamp, writes the specification, and runs the R QCA engine."),
    ("bullet", "When finished, a \"View Results\" link appears. Click it (or go to 6. Results in the top menu) to open the results for this run."),
    ("heading1", "7. Results"),
    ("body", "The Results page shows: Summary of parsimonious configurations and overall consistency/coverage; a legend for solution symbols (• present, ○ absent, − eliminated); solution tables for Complex, Parsimonious, and Intermediate solutions; Core vs Peripheral conditions; Necessity analysis; Configurational interpretation; Truth table; and Validation (R output and logs)."),
    ("body", "For categorical (multi-slice) runs you also get aggregate tables, necessity scores by slice, and slice-by-slice expandable blocks. A link to Configurational Topography is available from the top navigation or from the results area."),
    ("heading1", "8. Topography – Map cases and configurations"),
    ("body", "Configurational topography places each case and each parsimonious configuration in a 2D (or 3D) space so you can see proximity and assignment."),
    ("heading2", "Setup (Topography page)"),
    ("bullet", "Go to Topography in the top menu. Ensure a run is loaded (e.g. from Results)."),
    ("bullet", "Choose the case label column: the variable used to label points (e.g. country name, ID). For categorical runs, you can set a label column per slice."),
    ("bullet", "Optional: Upload a \"details\" CSV per slice (or one for cross-sectional) to add extra columns to hover tooltips. Match a column in your main data to a column in the details file, then pick which detail columns to show on hover."),
    ("bullet", "Click \"View Topography\" to open the plot page."),
    ("heading2", "Plot page"),
    ("bullet", "Proximity method: Weighted Euclidean, Fuzzy (min), Fuzzy (product), or Cosine. This defines how \"close\" a case is to each configuration."),
    ("bullet", "Assignment threshold: Cases above this closeness to their nearest config are shown as strongly assigned (larger/opaque); others can appear smaller or dimmer."),
    ("bullet", "View: 2D or 3D. In 3D you can rotate the plot; variance explained (PC1–PC3) is shown in the subtitle."),
    ("bullet", "Closeness encoding: Show closeness by marker opacity, size, or border thickness."),
    ("bullet", "Show Voronoi regions: Optional; displays config assignment regions (filled or boundaries only) in the embedded space."),
    ("bullet", "Show hulls by config: Optional convex hull around cases assigned to each config."),
    ("bullet", "Dim ambiguous (low margin): Optional; dims points that are between two configs (low assignment confidence)."),
    ("body", "The axes are principal components (PC1, PC2, or PC1–PC3 in 3D) from PCA on the predictor space—they are abstract directions of variation, not single variables. Configuration markers (C1, C2, …) are at the empirical centres of the cases that match each configuration. A short legend and footnote under the plot explain the encoding and that Voronoi/hulls are in the displayed space; true proximity is in the original predictor space."),
    ("heading1", "Tips"),
    ("bullet", "To rerun with different parameters: Go to 4. Parameters, change settings, then 5. Run and execute again."),
    ("bullet", "To reuse a run: On the Data page, use \"Resume a recent operation\" and open a previous run to view its results or topography without re-uploading."),
    ("bullet", "All outputs (spec, truth table, solutions, logs) are saved in the run folder under runs/ for reproducibility and sharing."),
]

def build_document():
    out = []
    for item in CONTENT:
        typ, raw = item[0], item[1]
        if typ == "title":
            out.append(para("title", [(raw, SZ_TITLE, True, False)]))
        elif typ == "heading1":
            out.append(para("heading1", [(raw, SZ_HEADING1, True, False)]))
        elif typ == "heading2":
            out.append(para("heading2", [(raw, SZ_HEADING2, False, True)]))
        elif typ == "body":
            out.append(para("body", [(raw, SZ_BODY, False, False)]))
        elif typ == "bullet":
            out.append(para("bullet", [("• " + raw, SZ_BODY, False, False)]))
        else:
            out.append(para("body", [(raw, SZ_BODY, False, False)]))
    body_xml = "\n".join("    " + p for p in out)
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
{body_xml}
    {SECT_PR}
  </w:body>
</w:document>"""

def styles_xml():
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:docDefaults>
    <w:rPrDefault>
      <w:rPr>
        <w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>
        <w:sz w:val="20"/>
        <w:szCs w:val="20"/>
      </w:rPr>
    </w:rPrDefault>
    <w:pPrDefault>
      <w:pPr>
        <w:spacing w:after="100" w:line="240" w:lineRule="auto"/>
      </w:pPr>
    </w:pPrDefault>
  </w:docDefaults>
  <w:style w:type="paragraph" w:styleId="Normal" w:default="1">
    <w:name w:val="Normal"/>
    <w:qFormat/>
    <w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="20"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Title">
    <w:name w:val="Title"/>
    <w:qFormat/>
    <w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:b/><w:sz w:val="44"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading1">
    <w:name w:val="Heading 1"/>
    <w:qFormat/>
    <w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:b/><w:sz w:val="28"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading2">
    <w:name w:val="Heading 2"/>
    <w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:i/><w:sz w:val="24"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="ListBullet">
    <w:name w:val="List Paragraph"/>
    <w:basedOn w:val="Normal"/>
    <w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="20"/></w:rPr>
  </w:style>
</w:styles>"""

def content_types_xml():
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
  <Override PartName="/word/fontTable.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.fontTable+xml"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
  <Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
</Types>"""

def font_table_xml():
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:fonts xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:font w:name="Times New Roman">
    <w:panose1 w:val="02020603050405020304"/>
    <w:charset w:val="00"/>
    <w:family w:val="roman"/>
    <w:pitch w:val="variable"/>
    <w:sig w:usb0="E0002AFF" w:usb1="C000785B" w:usb2="00000009" w:usb3="00000000"/>
  </w:font>
</w:fonts>"""

def rels_root():
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
</Relationships>"""

def rels_document():
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/fontTable" Target="fontTable.xml"/>
</Relationships>"""

def core_xml():
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"/>
"""

def app_xml():
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"/>
"""

def write_docx(path):
    doc_xml = build_document()
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml())
        zf.writestr("_rels/.rels", rels_root())
        zf.writestr("word/_rels/document.xml.rels", rels_document())
        zf.writestr("word/document.xml", doc_xml)
        zf.writestr("word/styles.xml", styles_xml())
        zf.writestr("word/fontTable.xml", font_table_xml())
        zf.writestr("docProps/core.xml", core_xml())
        zf.writestr("docProps/app.xml", app_xml())

if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    out_path = base / "fsQCA_How_To.docx"
    write_docx(out_path)
    print("Written:", out_path)
