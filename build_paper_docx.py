# build_paper_docx.py
# Generates fsQCA_Application_Paper.docx in IEEE-style two-column format:
# Times New Roman 10pt body, 12pt headings, proper spacing, figure placeholders.
# Uses only Python stdlib (no python-docx).

from pathlib import Path
import re
import zipfile
from xml.sax.saxutils import escape

# --- Font sizes in half-points (Word uses 2x point size) ---
SZ_TITLE = 48    # 24pt
SZ_AUTHOR = 22   # 11pt
SZ_ABSTRACT = 18 # 9pt
SZ_BODY = 20     # 10pt
SZ_HEADING1 = 24 # 12pt
SZ_HEADING2 = 24 # 12pt (italic)
SZ_CAPTION = 16  # 8pt

def esc(s):
    return escape(str(s)) if s else ""

def strip_md(s):
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"\*([^*]+)\*", r"\1", s)
    return s.strip()

# ---------- Paper content (sections and figure placements) ----------
# Structure: list of ("type", content). type = title, author, abstract, heading1, heading2, body, figure_placeholder, figure
# Research software platform paper: extends fsQCA workflow; not a methodological contribution.
CONTENT = [
    ("title", "fsQCA IDE: An Open-Source Platform for Extended Fuzzy-Set Qualitative Comparative Analysis Workflows"),
    ("author", "Akshat Lakhiwal"),
    ("author_affil", "Terry College of Business, University of Georgia, Athens, GA, USA  E-mail: akshat.lakhiwal@uga.edu"),
    ("abstract_label", "Abstract"),
    ("abstract", "Fuzzy-set Qualitative Comparative Analysis (fsQCA) is widely used across disciplines, but existing tools focus primarily on solution estimation. Researchers often lack integrated environments for post-estimation diagnostics, comparison across categorical slices (e.g. time, region, cohort), configuration proximity analysis, visual interpretation, and workflow reproducibility. This paper introduces an open-source interactive platform designed to extend the analytic workflow of fsQCA. The platform does not propose a new method; it provides computational research infrastructure that integrates with established estimation tools (e.g., the R QCA package) and adds a guided graphical interface, solution diagnostics (core vs. peripheral conditions, necessity analysis, pathway fragility), categorical analytics (stability, dominance concentration, substitution patterns, constraint tightening), and configurational topography for visual interpretation. Each run is stored in a timestamped directory with full specification and outputs for reproducibility. The paper documents platform capabilities, compares them with existing fsQCA tools, and demonstrates how the system supports richer and more transparent configurational analysis."),
    ("heading1", "I. INTRODUCTION"),
    ("body", "Qualitative Comparative Analysis (QCA) and its fuzzy-set variant (fsQCA) are widely used in the social and behavioral sciences to study how combinations of conditions relate to an outcome [1]\u2013[3]. Conducting fsQCA typically involves data preparation and calibration, selection of outcome and conditions, truth-table construction with consistency and frequency thresholds, parameter choices (e.g., logical remainders, solution type), and minimization to obtain complex, parsimonious, and intermediate solutions. Researchers then interpret solution terms and fit measures. A range of software supports the estimation step; the R package QCA [4], for example, provides a robust algorithmic core."),
    ("body", "Existing tools, however, focus primarily on solution estimation. Researchers lack integrated environments for several practical needs: post-estimation diagnostics (e.g., core vs. peripheral conditions, necessity analysis, pathway fragility), comparison of solutions across slices defined by a categorical dimension (e.g. time periods, regions), configuration proximity analysis, visual interpretation of cases and solution configurations, and workflow reproducibility with traceable, exportable outputs. As a result, analysts often combine multiple tools, scripts, and manual steps\u2014leading to fragmented workflows, limited interactive exploration, and reduced transparency."),
    ("body", "This paper introduces an open-source interactive platform designed to extend the analytic workflow of fsQCA. The platform is not a methodological contribution; it does not introduce a new variant of QCA or a new estimator. Instead, it functions as computational research infrastructure that extends the usability of fsQCA by providing an integrated environment for the steps that follow estimation: diagnostics, categorical analytics, visualization, and reproducible reporting."),
    ("body", "The purpose of this paper is to document platform capabilities, compare them with existing tools, and demonstrate how the system supports richer and more transparent configurational analysis. The remainder of the manuscript is organized as follows. Section II reviews the landscape of existing fsQCA tools and positions the platform as complementary infrastructure. Section III provides a high-level platform overview. Section IV summarizes system architecture. Section V describes workflow integration. Section VI details platform capabilities. Section VII presents visual analytics and configurational topography. Section VIII discusses reproducibility and transparency. Section IX states availability and licensing. Section X offers a short use case. Section XI notes limitations. Section XII concludes."),
    ("heading1", "II. LANDSCAPE OF EXISTING FSQCA TOOLS"),
    ("body", "A brief comparison of major fsQCA tools clarifies the practical gaps the platform addresses. The aim here is scholarly neutrality: each tool has distinct strengths and intended use; the fsQCA IDE is positioned as complementary, not as a replacement."),
    ("heading2", "A. fsQCA Software (Ragin & Davey)"),
    ("body", "The commercial fsQCA software (https://www.fsqca.com) is a longstanding desktop application for fuzzy-set analysis. Its strengths include a dedicated GUI, direct calibration, truth-table construction, and solution minimization. It is intended for researchers who prefer a standalone application without programming. Limitations in the context of extended workflows include limited integrated visualization of cases and configurations, no built-in multi-slice comparison or post-estimation analytics (e.g., solution stability, necessity trends across slices), and workflows that remain largely static-table oriented. Export and integration with other tools can require manual steps."),
    ("heading2", "B. R QCA Package"),
    ("body", "The QCA package (https://cran.r-project.org/package=QCA) is the dominant open-source engine for QCA in R. It provides rigorous implementation of truth tables, consistency measures, and minimization (complex, parsimonious, intermediate solutions), and is well documented [4]. Strengths include flexibility, scriptability, and alignment with methodological literature. It is intended for users comfortable with R. Limitations from a workflow perspective include the need for scripting or command-line use (no integrated GUI), no built-in configurational topography or proximity-based visualization, and no dedicated categorical post-estimation module. Researchers must assemble scripts and possibly other packages for diagnostics and multi-slice comparison."),
    ("heading2", "C. SetMethods Package"),
    ("body", "The SetMethods package (https://cran.r-project.org/package=SetMethods) extends R-based set-theoretic analysis with additional procedures and some visualization. Strengths include integration with the R ecosystem and support for advanced analyses. Intended use is script-based research. Limitations include the same fragmentation as script-based workflows: no single integrated environment for calibration \u2192 estimation \u2192 diagnostics \u2192 multi-slice comparison \u2192 visual interpretation, and limited interactive exploration for non-R users."),
    ("heading2", "D. Kirq (Tosmana)"),
    ("body", "Kirq (https://www.tosmana.net/kirq) is a graphical interface for QCA that reduces the need for coding. Strengths include accessibility for users who prefer a GUI. Intended use is cross-sectional and multi-value QCA with a visual workflow. Limitations in the present context include limited integrated support for categorical (multi-slice) fsQCA comparison, post-estimation diagnostics (e.g., core/peripheral, necessity tables, pathway fragility), and configurational topography or proximity-based visualization. Workflows may still require switching to other tools for deeper interpretation."),
    ("heading2", "E. Summary of Gaps"),
    ("body", "Across these tools, several capabilities remain underprovided in a single environment: (1) integrated visualization of cases and solution configurations in a proximity-based space, (2) cross-slice diagnostics (stability, necessity by slice, substitution, constraint tightening), (3) proximity-based interpretation (which cases align with which configurations), (4) unified workflows from data through estimation to diagnostics and export, and (5) interactive exploration without leaving the same application. The fsQCA IDE is designed as complementary infrastructure that fills these gaps while relying on established estimation engines (e.g., R QCA) rather than replacing them."),
    ("heading1", "III. PLATFORM OVERVIEW"),
    ("body", "The fsQCA IDE is an open-source, local desktop application that extends the analytic workflow of fsQCA. It is intended for researchers who perform or interpret fsQCA and who need post-estimation diagnostics, comparison across categorical slices, visual interpretation, and reproducible outputs in one environment."),
    ("body", "Target users and research stage. The platform supports researchers at the stage of analysis and interpretation: after (or in conjunction with) data preparation and calibration. It assumes that solution estimation is performed by a trusted engine (the R QCA package); the platform orchestrates that engine and adds a step-by-step interface, diagnostics, categorical analytics, and visualization. It is not aimed at introducing new estimation methods but at making the steps that follow estimation more integrated, transparent, and efficient."),
    ("body", "Integration with existing tools. The platform integrates with existing fsQCA estimation tools rather than replacing them. The core minimization logic is delegated to R scripts that call the QCA package. The platform provides the interface (data loading, variable selection, truth-table inspection, parameter setting), invokes the engine, and then adds value through post-estimation modules and visual analytics. This design keeps the platform aligned with established methodology while extending usability."),
    ("body", "Conceptual scope. At a high level, the platform offers: (1) a guided workflow from data through truth table, parameters, and run; (2) solution diagnostics (core vs. peripheral conditions, necessity analysis, configurational interpretation, pathway fragility); (3) categorical mode with multi-slice datasets (e.g. one CSV per year, region, or cohort), aggregate comparison, and dedicated categorical analytics; (4) configurational topography as an interactive visualization approach; and (5) structured, exportable outputs and timestamped run directories for reproducibility."),
    ("heading1", "IV. SYSTEM ARCHITECTURE"),
    ("body", "The system has three main conceptual components. R as the analytic engine: All fsQCA estimation\u2014truth-table construction, consistency measures, and solution minimization (complex, parsimonious, intermediate)\u2014is performed by R scripts that use the QCA package. The platform passes a structured specification to the engine and reads back results. Python and Dash as the interactive layer: The user-facing application is built with Python and Dash, providing a web-based interface that runs locally. This layer handles data upload and variable selection, displays the truth table and parameter forms, triggers the R engine, and presents results. It also implements post-estimation and categorical analytics in Python, and drives the configurational topography visualization. No data are sent to external servers. Modular design and reproducibility: Each analysis run is stored in a timestamped directory. The directory contains the full specification, the dataset path (stored portably), and all outputs (truth table, solution tables, diagnostics, logs). Re-running the same specification reproduces the analysis; run folders can be shared or archived. The project can be copied to another machine and used with relative paths."),
    ("heading1", "V. WORKFLOW INTEGRATION"),
    ("body", "Traditional workflow. In common practice, the researcher moves from data preparation and calibration to estimation (e.g., in R or another tool). Results appear as static tables. Post-estimation steps (necessity analysis, core vs. peripheral, multi-slice comparison) often require additional scripts or switching between tools. Visualization of cases and configurations, when done at all, is typically ad hoc. Interpretation is manual and traceability depends on the researcher's own documentation."),
    ("body", "Platform-enabled workflow. The platform supports a continuous path: data (and optional calibration) \u2192 estimation (via the embedded R engine) \u2192 interactive diagnostics \u2192 visualization \u2192 categorical comparison (when applicable) \u2192 exportable outputs. The same environment provides solution tables, necessity analysis, core/peripheral classification, pathway fragility, and\u2014in categorical mode\u2014aggregate comparison, stability metrics, dominance concentration, substitution mapping, and constraint tightening. Configurational topography allows interactive exploration of case\u2013configuration proximity in 2D or 3D. Results can be exported as self-contained HTML. Each run is stored with its full specification and outputs."),
    ("figure_placeholder", None),
    ("figure", "Figure 1. Integration of the fsQCA IDE into the Configurational Research Workflow. Left: Traditional workflow (Data \u2192 Calibration \u2192 Estimation \u2192 Static tables \u2192 Manual interpretation). Right: Platform-enabled workflow (Data \u2192 Calibration \u2192 Estimation \u2192 Interactive diagnostics \u2192 Visualization \u2192 Categorical comparison \u2192 Exportable outputs)."),
    ("heading1", "VI. PLATFORM CAPABILITIES"),
    ("heading2", "A. Solution Diagnostics"),
    ("body", "After estimation, researchers need to interpret which conditions are central and which are optional, and to assess necessity. The platform provides: Core vs. peripheral conditions\u2014from parsimonious and intermediate solutions, conditions are classified as core (present in both) or peripheral (only in intermediate). Necessity analysis\u2014a table of necessity consistency and coverage per condition (and negated condition) with configurable thresholds and a \"Necessary?\" flag. Aggregate summaries\u2014solution terms, overall consistency, and coverage in a clear layout; configurational interpretation text summarizes predictor roles and supporting configurations. Pathway fragility\u2014leave-one-condition-out coverage drop per configuration and per condition; high fragility indicates a structurally critical ingredient. These diagnostics reduce the need to switch to other tools or write custom code for standard post-estimation steps."),
    ("heading2", "B. Categorical (Multi-Slice) Analytics"),
    ("body", "When the same model is estimated on multiple slices (e.g. time periods, regions, cohorts), the platform provides: Stability metrics\u2014slice-to-slice configuration similarity and config-to-config best match. Dominance concentration\u2014Gini, HHI, and dominant share per slice. Substitution patterns\u2014top literal pairs by substitution score. Constraint tightening\u2014necessary-condition count and constraint strength per slice with adjustable necessity threshold. Outcome-threshold necessity\u2014tables and plots of necessity consistency across slices for user-selected outcome thresholds and variables. Causal phase transitions\u2014candidate regime-shift points from stability and indicator changes. Together, these analytics address fragmented multi-slice comparison in a single environment."),
    ("heading2", "C. Guided Workflow and Results Presentation"),
    ("body", "The platform guides the user through: data loading (single file or multi-slice), variable selection (outcome, conditions, optional negation), truth-table construction and inspection, parameter setting (consistency, frequency, PRI, remainders, solution type), and run execution. Results are presented in a single view: solution tables (complex, parsimonious, intermediate when requested), legend, core/peripheral, necessity, configurational interpretation, pathway fragility, and truth table. For categorical runs, the same view adds aggregate results, necessity by slice, line charts, and the categorical analytics sections above. This reduces errors from manual sequencing and improves transparency."),
    ("heading1", "VII. VISUAL ANALYTICS AND CONFIGURATIONAL TOPOGRAPHY"),
    ("body", "The platform implements an interactive visualization approach for interpreting cases and solution configurations. This is not presented as a new methodology but as a visualization capability that supports usability and interpretability within the platform. Purpose: Researchers often want to see how cases sit relative to solution configurations\u2014which cases are close to which configuration, and where ambiguity exists. The configurational topography feature addresses that gap by providing a proximity-based view of cases and configurations in two or three dimensions. Using the parsimonious solution terms and the same dataset, the platform computes a measure of \"closeness\" of each case to each solution configuration (e.g., weighted Euclidean, fuzzy membership, cosine-based). Cases and configuration centres are embedded in 2D or 3D (e.g., via PCA) for visualization. Cases can be coloured by nearest configuration, with opacity or size encoding closeness; optional \"margin\" can dim ambiguous cases. Configuration markers and optional Voronoi regions or convex hulls in the embedded space help readers see regions associated with each configuration. The result is an interactive Plotly figure (2D or 3D) with tooltips. For categorical runs, the user can view a single slice or all slices on one plot. The visualization is framed as an interactive approach implemented within the platform, emphasizing usability and interpretability rather than theoretical novelty."),
    ("figure_placeholder", None),
    ("figure", "Figure 2. Example configurational topography: cases and parsimonious solution configurations in a 2D embedding; cases coloured by nearest configuration with optional Voronoi regions or hulls."),
    ("heading1", "VIII. REPRODUCIBILITY AND TRANSPARENCY"),
    ("body", "The platform improves analytic traceability and transparency in several ways. Structured specification: Each run is driven by a machine-readable specification that records dataset path (stored portably), outcome, conditions, thresholds, and all parameters. Self-contained run directories: Every run is written to a timestamped directory containing the specification, truth table, solution tables, diagnostics, and logs. Re-running the same specification reproduces the analysis; the run directory can be archived or shared. Portable paths: Dataset and run paths are stored so that the project can be moved or cloned; paths relative to the project root are used where possible. Exportable results: The \"Export as HTML\" function produces a self-contained HTML file with result tables, diagnostics, and\u2014for categorical runs\u2014aggregate tables, necessity charts, and categorical analytics. Charts can remain interactive when viewed in a browser. Transparent access to engine output: Users can access raw engine outputs (e.g., results and solution JSON, logs) from the Results view. Together, these features support reproducible pipelines and clearer reporting, which are important for citation and trust in configurational research."),
    ("heading1", "IX. AVAILABILITY AND LICENSING"),
    ("body", "The platform is open source and designed for broad use and citation. License: The software is released under the MIT License. Source code: The source code is hosted on GitHub (repository URL to be inserted; e.g., https://github.com/[org]/fsQCA). Archival and DOI: If the software or a specific version is archived (e.g., Zenodo, OSF) and assigned a DOI, that DOI should be stated for citation. Citation: Users are encouraged to cite this paper (or its published/archived version) when reporting analyses performed with the software; citation instructions are provided within the software (e.g., in the application interface or README). Requirements: The platform runs locally and requires Python (with dependencies such as Dash, pandas, Plotly) and R with the QCA package. No data are sent to external servers."),
    ("heading1", "X. USE CASE / DEMONSTRATION"),
    ("body", "Consider a researcher who has run fsQCA for a single cross-section and obtained parsimonious and intermediate solutions. Without the platform, they might inspect solution tables and then separately compute necessity, core/peripheral classification, and pathway fragility (e.g., in R or by hand). With the platform, the same run yields in one view: solution tables, core vs. peripheral conditions, necessity table with thresholds, configurational interpretation text, and pathway fragility. The researcher can then open the configurational topography to see which cases fall near which configuration and which cases sit between configurations. Export as HTML produces a single file to share or append to supplementary materials. For a multi-slice design (e.g. multiple years or regions), the researcher would additionally see aggregate comparison, necessity by slice, stability and dominance metrics, and substitution/constraint-tightening analytics without switching tools. This demonstrates how the platform supports richer and more transparent interpretation and reporting compared to a workflow based only on static tables and ad hoc scripts."),
    ("heading1", "XI. LIMITATIONS"),
    ("body", "Configurational topography relies on dimensionality reduction (e.g., PCA) and proximity measures; the 2D/3D embedding can distort distances, and interpretation should take into account that the plot is an approximation. Voronoi regions and hulls are computed in the embedded space, not in the full predictor space. Proximity is defined in the condition (or embedding) space; the visual representation is an aid to interpretation, not a substitute for examining solution terms and consistency/coverage. User judgment remains necessary when drawing substantive conclusions. The platform's correctness for solution estimation depends on the embedded R engine (QCA package). Calibration and directional expectations are supported in the engine and spec; the default UI may not expose every advanced option in the current version. The application runs locally and requires R and Python; it does not provide a cloud or server deployment out of the box. These limitations are consistent with the platform's role as research infrastructure that extends workflow and interpretability rather than as a new methodology."),
    ("heading1", "XII. CONCLUSION"),
    ("body", "The fsQCA IDE is an open-source platform that extends the analytic workflow of fsQCA. It does not introduce a new method; it provides integrated infrastructure for post-estimation diagnostics, categorical (multi-slice) comparison, visual interpretation, and reproducible reporting. The platform addresses practical gaps in the researcher workflow: lack of integrated visualization, absence of cross-slice diagnostics in a single environment, limited support for proximity-based interpretation, fragmented workflows across multiple tools, and limited interactive exploration. By combining a guided interface with the R QCA package as the estimation engine and adding solution diagnostics, categorical analytics, and configurational topography, the platform supports workflow enhancement, analytic transparency, and expanded interpretive capacity. This paper has documented its capabilities, compared them with existing fsQCA tools, and described how it supports richer and more transparent configurational analysis. Researchers who use the platform in their work are encouraged to cite this paper (or its published/archived version) when reporting their analyses."),
    ("heading1", "REFERENCES"),
    ("body", "[1] C. C. Ragin, The Comparative Method: Moving Beyond Qualitative and Quantitative Strategies. Berkeley, CA: University of California Press, 1987. [2] B. Rihoux and C. C. Ragin, Eds., Configurational Comparative Methods: Qualitative Comparative Analysis (QCA) and Related Techniques. Thousand Oaks, CA: SAGE, 2009. [3] C. C. Ragin, Redesigning Social Inquiry: Fuzzy Sets and Beyond. Chicago, IL: University of Chicago Press, 2008. [4] A. Dusa, QCA with R: A Comprehensive Resource. Cham: Springer, 2019; R package QCA, https://cran.r-project.org/package=QCA."),
]

# ---------- OOXML building blocks ----------
# US Letter: 8.5" x 11" = 12240 x 15840 twips. Margins: 0.625" sides, 0.75" top, 1" bottom.
# Two columns, 0.25" between (360 twips).
SECT_PR = """<w:sectPr>
      <w:pgSz w:w="12240" w:h="15840"/>
      <w:pgMar w:top="1080" w:right="900" w:bottom="1440" w:left="900" w:gutter="0"/>
      <w:cols w:num="2" w:space="360" w:equalWidth="1"/>
      <w:docGrid w:linePitch="240"/>
    </w:sectPr>"""

def run_font(html_text, size, bold=False, italic=False, align=None):
    jc = ""
    if align == "center":
        jc = "<w:jc w:val=\"center\"/>"
    elif align == "both":
        jc = "<w:jc w:val=\"both\"/>"
    rpr = f"<w:rPr><w:rFonts w:ascii=\"Times New Roman\" w:hAnsi=\"Times New Roman\"/><w:sz w:val=\"{size}\"/>"
    if bold:
        rpr += "<w:b/>"
    if italic:
        rpr += "<w:i/>"
    rpr += "</w:rPr>"
    return f"<w:r>{rpr}<w:t xml:space=\"preserve\">{esc(html_text)}</w:t></w:r>"

# Track figure number for placeholder text
_fig_num = [0]

def para(style, runs_list, spacing_before=0, spacing_after=0):
    # runs_list: list of (text, size, bold, italic) or single str for default body
    # spacing in twips (e.g. 240 = 12pt line)
    ppr = "<w:pPr>"
    if style == "title":
        ppr += "<w:pStyle w:val=\"Title\"/><w:jc w:val=\"center\"/><w:spacing w:before=\"240\" w:after=\"120\"/>"
    elif style == "author":
        ppr += "<w:pStyle w:val=\"Author\"/><w:jc w:val=\"center\"/><w:spacing w:before=\"120\" w:after=\"60\"/>"
    elif style == "author_affil":
        ppr += "<w:pStyle w:val=\"Affiliation\"/><w:jc w:val=\"center\"/><w:spacing w:before=\"0\" w:after=\"240\"/>"
    elif style == "abstract_label":
        ppr += "<w:pStyle w:val=\"AbstractHeading\"/><w:jc w:val=\"center\"/><w:spacing w:before=\"240\" w:after=\"60\"/>"
    elif style == "abstract":
        ppr += "<w:pStyle w:val=\"Abstract\"/><w:spacing w:before=\"60\" w:after=\"240\"/>"
    elif style == "heading1":
        ppr += "<w:pStyle w:val=\"Heading1\"/><w:spacing w:before=\"240\" w:after=\"120\"/>"
    elif style == "heading2":
        ppr += "<w:pStyle w:val=\"Heading2\"/><w:spacing w:before=\"180\" w:after=\"60\"/>"
    elif style == "body":
        ppr += "<w:pStyle w:val=\"Normal\"/><w:jc w:val=\"both\"/><w:spacing w:before=\"0\" w:after=\"120\"/>"
    elif style == "figure":
        ppr += "<w:pStyle w:val=\"Caption\"/><w:jc w:val=\"center\"/><w:spacing w:before=\"60\" w:after=\"180\"/>"
    elif style == "figure_placeholder":
        ppr += "<w:pStyle w:val=\"Normal\"/><w:jc w:val=\"center\"/><w:spacing w:before=\"120\" w:after=\"0\"/>"
        ppr += "<w:pBdr><w:top w:val=\"dashed\" w:sz=\"6\" w:space=\"1\" w:color=\"808080\"/><w:bottom w:val=\"dashed\" w:sz=\"6\" w:space=\"1\" w:color=\"808080\"/><w:left w:val=\"dashed\" w:sz=\"6\" w:space=\"4\" w:color=\"808080\"/><w:right w:val=\"dashed\" w:sz=\"6\" w:space=\"4\" w:color=\"808080\"/></w:pBdr>"
    else:
        ppr += "<w:pStyle w:val=\"Normal\"/><w:spacing w:before=\"0\" w:after=\"120\"/>"
    ppr += "</w:pPr>"
    if isinstance(runs_list, str):
        runs_list = [(runs_list, SZ_BODY, False, False)]
    run_xml = "".join(
        run_font(t, sz, b, i) for (t, sz, b, i) in runs_list
    )
    return f"<w:p>{ppr}{run_xml}</w:p>"

def body_para(text):
    return para("body", [(strip_md(text), SZ_BODY, False, False)])

def build_document():
    global _fig_num
    _fig_num[0] = 0
    out = []
    for item in CONTENT:
        typ, raw = item[0], item[1]
        if typ == "title":
            out.append(para("title", [(raw, SZ_TITLE, True, False)]))
        elif typ == "author":
            out.append(para("author", [(raw, SZ_AUTHOR, False, False)]))
        elif typ == "author_affil":
            out.append(para("author_affil", [(raw, SZ_BODY, False, False)]))
        elif typ == "abstract_label":
            out.append(para("abstract_label", [("Abstract\u2014", SZ_ABSTRACT, True, True)]))
        elif typ == "abstract":
            out.append(para("abstract", [(raw, SZ_ABSTRACT, False, False)]))
        elif typ == "heading1":
            out.append(para("heading1", [(raw, SZ_HEADING1, True, False)]))
        elif typ == "heading2":
            out.append(para("heading2", [(raw, SZ_HEADING2, False, True)]))
        elif typ == "body":
            out.append(body_para(raw))
        elif typ == "figure_placeholder":
            _fig_num[0] += 1
            n = _fig_num[0]
            out.append(para("figure_placeholder", [(f"[ Insert Figure {n} here ]", 16, False, False)]))
        elif typ == "figure":
            out.append(para("figure", [(raw, SZ_CAPTION, False, False)]))
        else:
            out.append(body_para(raw))
    body_xml = "\n".join("    " + p for p in out)
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
{body_xml}
    {SECT_PR}
  </w:body>
</w:document>"""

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
        <w:spacing w:after="120" w:line="240" w:lineRule="auto"/>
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
    <w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:b/><w:sz w:val="48"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Author">
    <w:name w:val="Author"/>
    <w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="22"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Affiliation">
    <w:name w:val="Affiliation"/>
    <w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="20"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="AbstractHeading">
    <w:name w:val="Abstract Heading"/>
    <w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:b/><w:sz w:val="18"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Abstract">
    <w:name w:val="Abstract"/>
    <w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="18"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading1">
    <w:name w:val="Heading 1"/>
    <w:qFormat/>
    <w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:b/><w:sz w:val="24"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading2">
    <w:name w:val="Heading 2"/>
    <w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:i/><w:sz w:val="24"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Caption">
    <w:name w:val="Caption"/>
    <w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="16"/></w:rPr>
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
    out_path = base / "fsQCA_Application_Paper.docx"
    write_docx(out_path)
    print("Written:", out_path)
