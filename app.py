"""
app.py - Dash application for fsQCA analysis.
Run from the fsQCA project folder (or double-click Start fsQCA.bat).
"""

import dash
from dash import dcc, html, Input, Output, State, callback_context, dash_table, ALL, MATCH
import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import json
import os
import subprocess
import shutil
from pathlib import Path
from datetime import datetime
from typing import List, Optional, Tuple
import base64
import io
import uuid
import zipfile
from html import escape as html_escape

# Server-side cache for topography detail file data; key = upload_id, value = {"data": list, "columns": list}.
# Avoids storing large CSV in dcc.Store so upload callback responds quickly.
TOPOGRAPHY_DETAILS_CACHE = {}

from utils.spec_builder import build_spec, save_spec, validate_spec_dict
from fsqca_analysis import (
    parse_term_to_dict,
    match_terms,
    compute_core_peripheral,
    compute_necessity,
    compute_necessity_with_checks,
)
from fsqca_analysis.categorical_analytics import (
    build_per_year_configs,
    solution_stability,
    dominance_concentration,
    outcome_threshold_necessity,
    substitution_mapping,
    pathway_fragility,
    constraint_tightening,
    causal_phase_transitions,
    DEFAULT_OUTCOME_THRESHOLDS,
)

try:
    import plotly.graph_objects as go
    import plotly.io as pio
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False
    pio = None

# Configurational topography (optional)
try:
    from topography import (
        parse_config_terms,
        compute_topography,
        config_embedding_vectors,
        proximity_matrix,
        run_pca_on_predictor_space_k,
        distance_from_nearest,
        empirical_centers_in_embedding_space,
        assignment_margin,
        voronoi_grid_2d,
        voronoi_boundary_segments,
        convex_hull_per_config,
    )
    HAS_TOPGRAPHY = True
except ImportError:
    HAS_TOPGRAPHY = False

# Standard fsQCA notation: • presence, ○ absence, - eliminated (absent from term)
DOT_PRESENT = "•"
DOT_ABSENT = "○"
DOT_ELIMINATED = "−"


def term_to_dots(term_string, conditions):
    """Parse a solution term like 'A*~B*C' into dot notation per condition.
    Returns dict: condition -> '•' (present), '○' (absent), '−' (not in term).
    """
    if not term_string or not conditions:
        return {c: DOT_ELIMINATED for c in conditions}
    tokens = [t.strip() for t in str(term_string).split("*") if t.strip()]
    out = {}
    for c in conditions:
        if ("~" + c) in tokens:  # absent
            out[c] = DOT_ABSENT
        elif c in tokens:  # present
            out[c] = DOT_PRESENT
        else:
            out[c] = DOT_ELIMINATED
    return out


def _fmt_num(x):
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "—"
    if isinstance(x, str) and x.strip().upper() in ("NA", "N/A", "NULL", ""):
        return "—"
    try:
        return f"{float(x):.3f}".rstrip("0").rstrip(".")
    except (TypeError, ValueError):
        return "—"


def _load_cases_for_run(run_dir: Path):
    """Load calibrated-case data for a run: read spec, load dataset, apply negation. Returns (df, outcome, conditions) or (None, None, None)."""
    run_dir = Path(run_dir)
    spec_path = run_dir / "spec.json"
    if not spec_path.exists():
        return None, None, None
    try:
        with open(spec_path, "r", encoding="utf-8") as f:
            spec = json.load(f)
    except Exception:
        return None, None, None
    outcome = spec.get("outcome")
    conditions = spec.get("conditions") or []
    if not outcome or not conditions:
        return None, None, None
    ds = spec.get("dataset", "")
    if not ds or not Path(ds).exists():
        return None, outcome, conditions
    try:
        df = pd.read_csv(ds)
    except Exception:
        return None, outcome, conditions
    for c in list(df.columns):
        if c not in (conditions + [outcome]):
            continue
        if c in (spec.get("negated") or []):
            df[c] = 1.0 - df[c].astype(float)
    return df, outcome, conditions


def _core_peripheral_from_solutions(sol: dict, conditions: list):
    """Compute per-configuration core/peripheral from parsimonious and intermediate terms. Returns list of {config_id, term_str, core: [], peripheral: [], unmatched}."""
    par = sol.get("parsimonious") or {}
    inter = sol.get("intermediate") or {}
    par_terms = [t.get("term", "") for t in (par.get("terms") or []) if t.get("term")]
    inter_terms = [t.get("term", "") for t in (inter.get("terms") or []) if t.get("term")]
    if not conditions or (not par_terms and not inter_terms):
        return []
    par_dicts = [parse_term_to_dict(t, conditions) for t in par_terms]
    inter_dicts = [parse_term_to_dict(t, conditions) for t in inter_terms]
    mapping = match_terms(inter_dicts, par_dicts)
    result = []
    for i, int_d in enumerate(inter_dicts):
        par_idx = mapping[i][1] if i < len(mapping) else None
        par_d = par_dicts[par_idx] if par_idx is not None and par_idx < len(par_dicts) else None
        term_str = inter_terms[i] if i < len(inter_terms) else ""
        if par_d is None:
            # Unmatched: all specified in intermediate are peripheral
            cp = compute_core_peripheral(int_d, {c: None for c in conditions})
            result.append({"config_id": f"C{i+1}", "term_str": term_str, "core": [], "peripheral": cp["core"] + cp["peripheral"], "unmatched": True})
        else:
            cp = compute_core_peripheral(int_d, par_d)
            result.append({"config_id": f"C{i+1}", "term_str": term_str, "core": cp["core"], "peripheral": cp["peripheral"], "unmatched": False})
    return result


def _interpretation_roles(cp_list: list, conditions: list):
    """Compute predictor roles for Configurational Interpretation. Returns list of {Predictor, Role, Supporting Configurations}."""
    if not conditions:
        return []
    # Per condition (base name): core_configs, peripheral_configs
    core_configs: dict = {c: [] for c in conditions}
    peripheral_configs: dict = {c: [] for c in conditions}
    for item in cp_list:
        cid = item.get("config_id", "")
        for label in item.get("core") or []:
            base = label.lstrip("~")
            if base in core_configs:
                core_configs[base].append(cid)
        for label in item.get("peripheral") or []:
            base = label.lstrip("~")
            if base in peripheral_configs:
                peripheral_configs[base].append(cid)
    result = []
    for c in conditions:
        core_count = len(core_configs.get(c, []))
        per_count = len(peripheral_configs.get(c, []))
        supporting = sorted(set((core_configs.get(c, []) + peripheral_configs.get(c, []))))
        supporting_str = ", ".join(supporting) if supporting else "—"
        if core_count >= 2:
            role = "Recurring Core"
        elif core_count >= 1 and per_count >= 1:
            role = "Role Shifting"
        elif per_count >= 1:
            role = "Contextual (Always Peripheral)"
        else:
            role = "Irrelevant (Absent)"
        result.append({"Predictor": c, "Role": role, "Supporting Configurations": supporting_str})
    return result


def _section_a_solution_table(sol: dict):
    """Section A: Solution Table — Configuration | Raw Coverage | Unique Coverage | Consistency (parsimonious only)."""
    par = sol.get("parsimonious") or {}
    terms = par.get("terms") or []
    if not terms:
        return html.Div([html.H6("Solution Table", className="mb-2"), html.P("No parsimonious solution terms.", className="text-muted")], className="mb-4")
    rows = []
    for i, t in enumerate(terms):
        term_str = t.get("term", "")
        rows.append({
            "Configuration": term_str or f"C{i+1}",
            "Raw Coverage": _fmt_num(t.get("raw_coverage")),
            "Unique Coverage": _fmt_num(t.get("unique_coverage")),
            "Consistency": _fmt_num(t.get("consistency")),
        })
    return html.Div([
        html.H6("Solution Table", className="mb-2"),
        html.P([
            "Primary fsQCA solution output (parsimonious). ",
            html.Em("Example: Raw coverage = share of outcome membership explained by this configuration; unique coverage = share explained only by this configuration; consistency = degree to which cases in the configuration show the outcome (e.g. 0.85 means 85% of membership in this path is in the outcome)."),
        ], className="text-muted small mb-2"),
        dash_table.DataTable(
            data=rows,
            columns=[{"name": c, "id": c} for c in ["Configuration", "Raw Coverage", "Unique Coverage", "Consistency"]],
            page_action="none",
            style_table={"overflowX": "auto"},
            style_cell={"textAlign": "left", "padding": "6px 8px"},
        ),
    ], className="mb-4")


def _section_b_core_peripheral(sol: dict, conditions: list):
    """Section B: Core vs Peripheral (configuration-level). One row per configuration. Returns (html, peripheral_empty_warning)."""
    cp_list = _core_peripheral_from_solutions(sol, conditions)
    peripheral_empty = True
    if cp_list:
        for item in cp_list:
            if item.get("peripheral"):
                peripheral_empty = False
                break
    else:
        peripheral_empty = False
    warning = None
    if peripheral_empty and cp_list:
        warning = "Peripheral conditions not detected. Verify intermediate vs parsimonious matching."
    if not cp_list:
        return html.Div([
            html.H6("Core vs Peripheral (Configuration-Level)", className="mb-2"),
            html.P("No configurations to classify.", className="text-muted"),
        ], className="mb-4"), None
    rows = []
    for item in cp_list:
        core_str = ", ".join(item["core"]) if item["core"] else "—"
        per_str = ", ".join(item["peripheral"]) if item["peripheral"] else "—"
        if item.get("unmatched"):
            per_str = (per_str + " (no parsimonious match)") if per_str != "—" else "no parsimonious match"
        rows.append({"Configuration": item.get("term_str", item["config_id"]), "Core Conditions": core_str, "Peripheral Conditions": per_str})
    content = [
        html.H6("Core vs Peripheral (Configuration-Level)", className="mb-2"),
        html.P([
            "Core = in BOTH parsimonious and intermediate. Peripheral = ONLY in intermediate. Match by condition overlap. ",
            html.Em("Example: If configuration A*B*~C appears in parsimonious and A*B*~C*D in intermediate, then A, B, ~C are core (in both) and D is peripheral (only in intermediate)."),
        ], className="text-muted small mb-2"),
    ]
    if warning:
        content.append(html.Div(html.P(warning, className="text-warning mb-2"), className="alert alert-warning"))
    content.append(dash_table.DataTable(
        data=rows,
        columns=[{"name": c, "id": c} for c in ["Configuration", "Core Conditions", "Peripheral Conditions"]],
        page_action="none",
        style_table={"overflowX": "auto"},
        style_cell={"textAlign": "left", "padding": "6px 8px"},
    ))
    return html.Div(content, className="mb-4"), warning


def _section_c_necessity_analysis(run_dir: Path, cases_df, outcome: str, conditions: list, spec: dict):
    """Section C: Necessity Analysis (dataset-level) with sanity checks. Column Necessary? = TRUE/FALSE."""
    if cases_df is None or outcome not in cases_df.columns:
        return html.Div()
    nec_cons = float(spec.get("nec_cons_threshold", 0.90))
    nec_cov = float(spec.get("nec_cov_threshold", 0.10))
    try:
        nec_df, warnings = compute_necessity_with_checks(
            cases_df, outcome, conditions,
            threshold_cons=nec_cons, threshold_cov=nec_cov,
        )
    except Exception:
        return html.Div()
    if nec_df.empty:
        return html.Div()
    rows = nec_df.to_dict("records")
    content = [
        html.H6("Necessity Analysis", className="mb-2"),
        html.P([
            "Consistency_Nec = sum(min(X,Y))/sum(Y). Coverage_Nec = sum(min(X,Y))/sum(X). Necessary? = TRUE if Cons_Nec ≥ {0} and Cov_Nec ≥ {1}. ".format(nec_cons, nec_cov),
            html.Em("Example: If condition X has Cons_Nec = 0.95 and Cov_Nec = 0.40, then in 95% of outcome membership X is present (consistent with necessity), and 40% of X's membership overlaps with the outcome (non-trivial)."),
        ], className="text-muted small mb-2"),
    ]
    for w in warnings:
        content.append(html.Div(html.P(w, className="mb-0"), className="alert alert-warning"))
    content.append(dash_table.DataTable(
        data=rows,
        columns=[{"name": c, "id": c} for c in ["Condition", "ConsNec", "CovNec", "Necessary?"]],
        page_action="none",
        style_table={"overflowX": "auto"},
        style_cell={"textAlign": "left", "padding": "6px 8px"},
    ))
    return html.Div(content, className="mb-4")


def _section_d_configurational_interpretation(cp_list: list, conditions: list):
    """Section D: Configurational Interpretation — Predictor | Role | Supporting Configurations."""
    roles = _interpretation_roles(cp_list, conditions)
    if not roles:
        return html.Div([
            html.H6("Configurational Interpretation", className="mb-2"),
            html.P("No conditions to interpret.", className="text-muted"),
        ], className="mb-4")
    return html.Div([
        html.H6("Configurational Interpretation", className="mb-2"),
        html.P([
            "Roles: Recurring Core (core in ≥2 configs), Role Shifting (core in one, peripheral in another), Contextual (always peripheral), Irrelevant (absent). ",
            html.Em("Example: If 'R&D' is core in configs C1 and C2 but peripheral in C3, its role is Role Shifting; if it is core in C1, C2, and C3, it is Recurring Core."),
        ], className="text-muted small mb-2"),
        dash_table.DataTable(
            data=roles,
            columns=[{"name": c, "id": c} for c in ["Predictor", "Role", "Supporting Configurations"]],
            page_action="none",
            style_table={"overflowX": "auto"},
            style_cell={"textAlign": "left", "padding": "6px 8px"},
        ),
    ], className="mb-4")


def _render_year_results_block(run_dir: Path, year_label: str):
    """One collapsible block for a year: full fsQCA solution tables (Complex, Parsimonious, Intermediate), Section A–D, truth table, R logs."""
    run_dir = Path(run_dir)
    sol_path = run_dir / "solutions.json"
    if not sol_path.exists():
        return html.Details([
            html.Summary(f"▶ {year_label} Results", style={"cursor": "pointer", "fontWeight": "bold"}),
            html.Div(html.P("No solutions.json.", className="text-muted p-3"), className="border-top"),
        ], className="border rounded p-2 mb-2")
    with open(sol_path, "r") as f:
        sol = json.load(f)
    conditions = sol.get("conditions") or []
    outcome = sol.get("outcome", "OUT")
    negate = sol.get("negate_outcome", False)
    blocks = []
    # Legend for solution tables
    blocks.append(html.Div([
        html.H6("Legend", className="mb-2"),
        html.Ul([
            html.Li([html.Span("•", className="me-2"), " = condition present in term"]),
            html.Li([html.Span("○", className="me-2"), " = condition absent in term (~)"]),
            html.Li([html.Span("−", className="me-2"), " = condition eliminated from this term"]),
        ], className="list-unstyled small mb-3"),
    ], className="border rounded p-2 bg-light mb-3"))
    # Full fsQCA solution tables (Complex, Parsimonious, Intermediate)
    for label, key in [
        ("Complex (conservative) solution", "complex"),
        ("Parsimonious solution", "parsimonious"),
        ("Intermediate solution", "intermediate"),
    ]:
        block = sol.get(key)
        if block is not None:
            blocks.append(render_fsqca_solution_table(label, block, outcome, conditions, negate))
    # Section A (compact summary)
    blocks.append(_section_a_solution_table(sol))
    # B, C, D
    block_b, _ = _section_b_core_peripheral(sol, conditions)
    blocks.append(block_b)
    cases_df, _, _ = _load_cases_for_run(run_dir)
    spec = {}
    if (run_dir / "spec.json").exists():
        try:
            with open(run_dir / "spec.json", "r", encoding="utf-8") as f:
                spec = json.load(f)
        except Exception:
            pass
    blocks.append(_section_c_necessity_analysis(run_dir, cases_df, outcome, conditions, spec))
    cp_list = _core_peripheral_from_solutions(sol, conditions)
    blocks.append(_section_d_configurational_interpretation(cp_list, conditions))
    # (5) Pathway Fragility (expand/contract)
    configs_frag = build_per_year_configs(str(year_label), sol, conditions)
    if cases_df is not None and outcome and conditions and configs_frag:
        try:
            frag_rows = pathway_fragility(cases_df, outcome, conditions, configs_frag, term_key="term_int")
            if frag_rows:
                frag_table = dash_table.DataTable(
                    data=frag_rows,
                    columns=[{"name": c, "id": c} for c in ["Config", "Condition_dropped", "Coverage_baseline", "Coverage_reduced", "Coverage_drop", "Fragility_score"]],
                    page_action="none",
                    style_table={"overflowX": "auto"},
                    style_cell={"textAlign": "left", "padding": "6px 8px"},
                )
                blocks.append(html.Details([
                    html.Summary("(5) Pathway Fragility", style={"cursor": "pointer", "fontWeight": "bold"}),
                    html.Div([
                        html.P("Leave-one-condition-out: how much coverage drops when a condition is removed. High fragility = structurally critical ingredient.", className="text-muted small mb-2"),
                        frag_table,
                    ], className="p-3 border-top"),
                ], className="border rounded p-2 mb-2"))
        except Exception:
            pass
    # Truth table (bold rows that match user's parameters: OUT = 1)
    tt_path = run_dir / "truth_table.csv"
    if tt_path.exists():
        try:
            df = pd.read_csv(tt_path)
            df.insert(0, "Index", range(1, len(df) + 1))
            out_col = None
            for c in df.columns:
                if c.upper() == "OUT":
                    out_col = c
                    break
            style_tt = []
            if out_col is not None:
                for i in range(len(df)):
                    val = df.iloc[i][out_col]
                    if val == 1 or (isinstance(val, str) and val.strip() == "1"):
                        style_tt.append({"if": {"row_index": i}, "fontWeight": "bold"})
            blocks.append(html.Div([
                html.H6("Truth table", className="mt-4 mb-2"),
                html.P("Rows in bold match your parameters (OUT = 1).", className="text-muted small mb-2"),
                dash_table.DataTable(
                    data=df.to_dict("records"),
                    columns=[{"name": i, "id": i} for i in df.columns],
                    page_action="none",
                    virtualization=False,
                    style_table={"overflowX": "auto"},
                    style_cell={"textAlign": "left", "padding": "6px 8px"},
                    style_data_conditional=style_tt,
                ),
            ], className="mb-3"))
        except Exception:
            pass
    # R logs and output files
    blocks.append(html.Div([
        html.Details([
            html.Summary("Validation — R output files and log", style={"cursor": "pointer", "fontWeight": "bold", "marginTop": "1rem"}),
            html.Div(_render_raw_r_output(run_dir), className="mt-3"),
        ], className="border rounded p-3 bg-light"),
    ]))
    return html.Details([
        html.Summary(f"▶ {year_label} Results", style={"cursor": "pointer", "fontWeight": "bold"}),
        html.Div(blocks, className="p-3 border-top"),
    ], className="border rounded p-2 mb-2", open=False)


def _render_single_run_tables(run_dir):
    """Render standard fsQCA solution tables (Complex, Parsimonious, Intermediate), then sections A–D, truth table and validation for one run (cross-sectional)."""
    out = []
    solutions_path = run_dir / "solutions.json"
    if not solutions_path.exists():
        out.append(html.P("No solutions.json.", className="text-muted"))
        return out
    with open(solutions_path, "r") as f:
        sol = json.load(f)
    conditions = sol.get("conditions") or []
    outcome = sol.get("outcome", "OUT")
    negate = sol.get("negate_outcome", False)
    # Legend for solution tables (standard fsQCA style)
    out.append(html.Div([
        html.H6("Legend", className="mb-2"),
        html.Ul([
            html.Li([html.Span("•", className="me-2"), " = condition present in term"]),
            html.Li([html.Span("○", className="me-2"), " = condition absent in term (~)"]),
            html.Li([html.Span("−", className="me-2"), " = condition eliminated from this term"]),
        ], className="list-unstyled small mb-3"),
    ], className="border rounded p-2 bg-light mb-3"))
    # All three solutions in standard fsQCA style (Complex, Parsimonious, Intermediate)
    for label, key in [
        ("Complex (conservative) solution", "complex"),
        ("Parsimonious solution", "parsimonious"),
        ("Intermediate solution", "intermediate"),
    ]:
        block = sol.get(key)
        if block is not None:
            out.append(render_fsqca_solution_table(label, block, outcome, conditions, negate))
    out.append(_section_a_solution_table(sol))
    block_b, _ = _section_b_core_peripheral(sol, conditions)
    out.append(block_b)
    cases_df, _, _ = _load_cases_for_run(run_dir)
    spec = {}
    spec_path = Path(run_dir) / "spec.json"
    if spec_path.exists():
        try:
            with open(spec_path, "r", encoding="utf-8") as f:
                spec = json.load(f)
        except Exception:
            pass
    out.append(_section_c_necessity_analysis(run_dir, cases_df, outcome, conditions, spec))
    cp_list = _core_peripheral_from_solutions(sol, conditions)
    out.append(_section_d_configurational_interpretation(cp_list, conditions))
    tt_path = run_dir / "truth_table.csv"
    if tt_path.exists():
        try:
            df = pd.read_csv(tt_path)
            df.insert(0, "Index", range(1, len(df) + 1))
            out_col = None
            for c in df.columns:
                if c.upper() == "OUT":
                    out_col = c
                    break
            style_tt = []
            if out_col is not None:
                for i in range(len(df)):
                    val = df.iloc[i][out_col]
                    if val == 1 or (isinstance(val, str) and val.strip() == "1"):
                        style_tt.append({"if": {"row_index": i}, "fontWeight": "bold"})
            out.append(html.Div([
                html.H6("Truth table", className="mt-3 mb-2"),
                html.P("Rows in bold match your parameters (OUT = 1).", className="text-muted small mb-2"),
                dash_table.DataTable(
                    data=df.to_dict("records"),
                    columns=[{"name": i, "id": i} for i in df.columns],
                    page_action="none",
                    virtualization=False,
                    style_table={"overflowX": "auto"},
                    style_cell={"textAlign": "left", "padding": "6px 8px"},
                    style_data_conditional=style_tt,
                )
            ], className="mb-3"))
        except Exception:
            pass
    # Validation (R spec + log only) is in the layout section below; do not duplicate solution tables/CSVs here
    return out


def _render_raw_r_output(run_dir, cross_sectional=False):
    """Build HTML for spec, CSVs, solutions.json, and R log for a run directory.
    For cross_sectional=True only spec and log are shown so solution results are not duplicated."""
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        return html.P("Run directory not found.", className="text-muted")
    if cross_sectional:
        files_to_show = [
            ("spec.json", "Spec (input to R)"),
            ("logs.txt", "R log"),
        ]
    else:
        files_to_show = [
            ("spec.json", "Spec (input to R)"),
            ("truth_table.csv", "Truth table (R output)"),
            ("complex.csv", "Complex solution (R output)"),
            ("parsimonious.csv", "Parsimonious solution (R output)"),
            ("intermediate.csv", "Intermediate solution (R output)"),
            ("solutions.json", "Solutions JSON"),
            ("logs.txt", "R log"),
        ]
    parts = []
    for fname, label in files_to_show:
        path = run_dir / fname
        if not path.exists():
            continue
        try:
            if path.suffix.lower() == '.json':
                with open(path, 'r', encoding='utf-8') as f:
                    raw = json.dumps(json.load(f), indent=2)
            else:
                with open(path, 'r', encoding='utf-8', errors='replace') as f:
                    raw = f.read()
        except Exception as e:
            raw = f"(Could not read: {e})"
        parts.append(html.Div([
            html.H6(label, className="mt-3 mb-1 text-secondary"),
            html.Pre(raw, className="bg-white border p-3 small overflow-auto", style={"maxHeight": "300px", "fontSize": "0.75rem"})
        ]))
    if not parts:
        return html.P("No R output files found in this run.", className="text-muted")
    return html.Div(parts)


def render_fsqca_solution_table(solution_label, solution_data, outcome, conditions, negate_outcome):
    """Build an fsQCA-style solution table (dot notation) from solutions.json block."""
    if not solution_data or not solution_data.get("terms"):
        msg = (solution_data or {}).get("message") or "No solution terms. Try: set PRI cutoff to 0 (Parameters), lower consistency threshold, include remainders, or check outcome coding in the truth table."
        return html.Div([
            html.H5(solution_label, className="mt-4 mb-2"),
            html.P(msg, className="text-muted")
        ], className="mb-4")
    terms = solution_data["terms"]
    outcome_symbol = DOT_ABSENT if negate_outcome else DOT_PRESENT
    # Headers: full condition names visible (wrap if long)
    header_style = {
        "textAlign": "center",
        "padding": "8px 6px",
        "fontSize": "0.85rem",
        "wordBreak": "break-word",
        "whiteSpace": "normal",
        "minWidth": "3rem",
        "maxWidth": "180px",
    }
    headers = ["Outcome"] + list(conditions) + ["Raw cov.", "Unique cov.", "Consistency"]
    header_cells = [html.Th(h, style=header_style) for h in headers]
    rows = []
    for t in terms:
        term_str = t.get("term", "")
        dots = term_to_dots(term_str, conditions)
        row = [outcome_symbol] + [dots.get(c, DOT_ELIMINATED) for c in conditions]
        row += [_fmt_num(t.get("raw_coverage")), _fmt_num(t.get("unique_coverage")), _fmt_num(t.get("consistency"))]
        rows.append(row)
    # No "Overall solution" row — overall consistency/coverage are in the Summary above
    cell_style = {"textAlign": "center", "fontFamily": "ui-monospace, monospace", "padding": "8px 6px", "fontSize": "0.9rem"}
    body = [html.Tr([html.Td(c, style=cell_style) for c in row]) for row in rows]
    table = html.Table(
        [html.Thead(html.Tr(header_cells)), html.Tbody(body)],
        className="table table-bordered table-sm",
        style={"width": "100%", "tableLayout": "auto"}
    )
    wrapper = html.Div(table, style={"overflowX": "auto", "marginBottom": "1rem"})
    return html.Div([html.H5(solution_label, className="mt-4 mb-2"), wrapper], className="mb-4")


def find_rscript():
    """Find Rscript executable: prefer tools/R (portable), then PATH, then common Windows locations."""
    project_root = Path(__file__).resolve().parent
    portable = project_root / "tools" / "R" / "bin" / "Rscript.exe"
    if portable.exists():
        return str(portable)
    rscript = shutil.which("Rscript")
    if rscript:
        return rscript
    # Common Windows R locations
    for base in [Path("C:/Program Files/R"), Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "R"]:
        if not base.exists():
            continue
        for r_dir in sorted(base.glob("R-*"), reverse=True):
            exe = r_dir / "bin" / "Rscript.exe"
            if exe.exists():
                return str(exe)
    return None


def _rscript_env(rscript_path: Optional[str]):
    """Return env dict for subprocess when calling Rscript; set R_HOME if using portable tools/R."""
    env = os.environ.copy()
    if not rscript_path:
        return env
    p = Path(rscript_path).resolve()
    # If Rscript is under .../tools/R/bin/Rscript.exe, set R_HOME to .../tools/R
    try:
        if "tools" in p.parts and "R" in p.parts and p.name == "Rscript.exe":
            r_home = p.parent.parent  # bin -> R
            env["R_HOME"] = str(r_home)
    except Exception:
        pass
    return env


def _r_packages_required_message():
    """Return an HTML message telling the user to install R packages (QCA, jsonlite)."""
    return html.Div([
        html.P("R is installed but the required R packages are missing.", className="text-danger mb-2"),
        html.P("fsQCA IDE needs the QCA and jsonlite packages. Install them in one of these ways:", className="mb-2"),
        html.Ol([
            html.Li([
                "From a terminal in the fsQCA folder: ",
                html.Code("Rscript engine/install_r_packages.R", className="bg-light px-1"),
            ]),
            html.Li([
                "Or open R and run: ",
                html.Code('install.packages(c("QCA", "jsonlite"))', className="bg-light px-1"),
            ]),
        ], className="mb-2"),
        html.P("Then restart the application and try again.", className="text-muted small"),
    ], className="border rounded p-3 bg-light")


def check_r_packages(rscript: str):
    """Run engine/check_r_packages.R; return (True, None) if OK, (False, html_message) if packages missing."""
    project_root = Path(__file__).resolve().parent
    try:
        result = subprocess.run(
            [rscript, "engine/check_r_packages.R"],
            capture_output=True,
            text=True,
            cwd=str(project_root),
            env=_rscript_env(rscript),
            timeout=30,
        )
        if result.returncode == 0:
            return True, None
        return False, _r_packages_required_message()
    except Exception:
        return False, _r_packages_required_message()


def _r_error_friendly_message(stderr_text: str, stdout_text: str) -> Optional[html.Div]:
    """If R failed due to missing package (e.g. QCA), return a friendly HTML message; else return None."""
    combined = (stderr_text or "") + "\n" + (stdout_text or "")
    if "no package called" in combined or "MISSING:" in combined or "there is no package" in combined.lower():
        return _r_packages_required_message()
    return None


PROJECT_ROOT = Path(__file__).resolve().parent

app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.BOOTSTRAP],
    suppress_callback_exceptions=True,
)
APP_NAME = "fsQCA IDE"  # fuzzy-set Qualitative Comparative Analysis — Integrated Development Environment
app.title = APP_NAME

(PROJECT_ROOT / "data").mkdir(exist_ok=True)
(PROJECT_ROOT / "runs").mkdir(exist_ok=True)
(PROJECT_ROOT / "specs").mkdir(exist_ok=True)

RECENT_OPERATIONS_FILE = PROJECT_ROOT / "recent_operations.json"
MAX_RECENT_OPERATIONS = 5
CATEGORICAL_SUMMARY_JSON = "categorical_summary.json"
CATEGORICAL_SUMMARY_JSON_LEGACY = "longitudinal_summary.json"


def _categorical_summary_path(run_dir: Path) -> Optional[Path]:
    """Resolve summary JSON for a multi-dataset parent run; new filename first, then legacy."""
    run_dir = Path(run_dir)
    p = run_dir / CATEGORICAL_SUMMARY_JSON
    if p.is_file():
        return p
    leg = run_dir / CATEGORICAL_SUMMARY_JSON_LEGACY
    if leg.is_file():
        return leg
    return None


def _is_categorical_parent_run(run_dir: Path) -> bool:
    return _categorical_summary_path(run_dir) is not None


def _spec_categorical_datasets(spec: Optional[dict]) -> list:
    if not isinstance(spec, dict):
        return []
    v = spec.get("categorical_datasets") or spec.get("longitudinal_datasets")
    return v if isinstance(v, list) else []


def _spec_categorical_analysis_name(spec: Optional[dict]) -> str:
    if not isinstance(spec, dict):
        return ""
    v = spec.get("categorical_analysis_name") or spec.get("longitudinal_analysis_name")
    return str(v).strip() if v else ""



def _resolve_data_path(path_str):
    """Resolve dataset path to absolute for CSV reads. Relative paths are vs PROJECT_ROOT."""
    if not path_str or not str(path_str).strip():
        return None
    p = Path(str(path_str).strip())
    if p.is_absolute():
        return str(p)
    return str((PROJECT_ROOT / p).resolve())


def _resolve_run_dir(run_id):
    """Resolve run_id (relative or absolute) to a Path. Relative paths are interpreted relative to PROJECT_ROOT so the app is portable."""
    if not run_id:
        return None
    run_id = str(run_id).strip()
    if not run_id:
        return None
    p = Path(run_id)
    if p.is_absolute():
        return p
    return PROJECT_ROOT / run_id


def _dataset_path_for_spec(dataset_str):
    """Return a path string for use in spec.json: relative to PROJECT_ROOT when under it (portable), else absolute."""
    if not dataset_str:
        return ""
    p = (PROJECT_ROOT / dataset_str) if not Path(dataset_str).is_absolute() else Path(dataset_str)
    p = p.resolve()
    try:
        rel = p.relative_to(PROJECT_ROOT)
        return str(rel).replace("\\", "/")
    except ValueError:
        return str(p)


def _run_dir_to_store(run_dir_path):
    """Convert a run directory Path to the string to store in current-run-id and recent_operations (relative for portability)."""
    if run_dir_path is None:
        return None
    p = Path(run_dir_path)
    try:
        rel = p.relative_to(PROJECT_ROOT)
        return str(rel).replace("\\", "/")
    except ValueError:
        return str(p)


def load_recent_operations(mode: Optional[str]) -> List[dict]:
    """Load last N operations for the given mode (cross_sectional or categorical). Only includes runs that still exist."""
    if mode not in ("cross_sectional", "categorical"):
        return []
    if not RECENT_OPERATIONS_FILE.exists():
        return []
    try:
        with open(RECENT_OPERATIONS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        # Support both old format (single "operations") and new (per-mode)
        if mode == "categorical":
            ops = data.get("categorical") or data.get("longitudinal") or []
        elif mode in data:
            ops = data.get(mode) or []
        else:
            ops = data.get("operations") or []
        out = []
        for o in ops:
            run_id = o.get("run_id")
            resolved = _resolve_run_dir(run_id)
            if run_id and resolved is not None and resolved.is_dir():
                out.append(o)
            if len(out) >= MAX_RECENT_OPERATIONS:
                break
        return out
    except Exception:
        return []


def save_recent_operation(
    run_id: str,
    outcome: str,
    conditions: List[str],
    dataset_name: str = "",
    mode: Optional[str] = None,
    analysis_name: Optional[str] = None,
    categorical_filenames: Optional[List[str]] = None,
) -> None:
    """Append a completed run to recent operations for the given mode (max 5 per mode).
    For categorical: use analysis_name if set, else build label from categorical_filenames (file1, file2, ...)."""
    if mode not in ("cross_sectional", "categorical"):
        return
    display_name = dataset_name or ""
    if mode == "categorical" and (analysis_name or categorical_filenames):
        if analysis_name and str(analysis_name).strip():
            display_name = str(analysis_name).strip()
        elif categorical_filenames:
            names = [n.strip() for n in categorical_filenames if n and str(n).strip()]
            if len(names) <= 4:
                display_name = ", ".join(names)
            else:
                display_name = f"{names[0]}, {names[1]}, ... {names[-1]}"
    if not display_name:
        display_name = dataset_name or ""
    try:
        data = {"cross_sectional": [], "categorical": []}
        if RECENT_OPERATIONS_FILE.exists():
            with open(RECENT_OPERATIONS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            # Migrate old "operations" into cross_sectional
            if "operations" in data and "cross_sectional" not in data:
                data["cross_sectional"] = data.pop("operations", [])[:MAX_RECENT_OPERATIONS]
            for k in ("cross_sectional", "categorical"):
                if k not in data or not isinstance(data[k], list):
                    data[k] = []
            if "longitudinal" in data and isinstance(data.get("longitudinal"), list):
                if not data["categorical"]:
                    data["categorical"] = list(data["longitudinal"])[:MAX_RECENT_OPERATIONS]
                del data["longitudinal"]
        existing = (data.get(mode) or [])[:MAX_RECENT_OPERATIONS]
        entry = {
            "run_id": str(run_id),
            "timestamp": datetime.now().isoformat(),
            "outcome": outcome or "",
            "conditions": list(conditions) if conditions else [],
            "dataset_name": display_name,
        }
        new_ops = [entry] + [o for o in existing if o.get("run_id") != str(run_id)]
        data[mode] = new_ops[:MAX_RECENT_OPERATIONS]
        with open(RECENT_OPERATIONS_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception:
        pass

# Top-level navigation (always visible)
TOP_NAV = [
    {"label": "Home", "path": "/"},
    {"label": "About", "path": "/about"},
]
# Step ribbon (shown below top nav when analysis mode is set)
STEP_NAV = [
    {"label": "1. Data", "path": "/data"},
    {"label": "2. Descriptives", "path": "/descriptives"},
    {"label": "3. Variables", "path": "/variables"},
    {"label": "4. Truth table", "path": "/truth-table"},
    {"label": "5. Parameters", "path": "/parameters"},
    {"label": "6. Run", "path": "/run"},
    {"label": "7. Results", "path": "/results"},
    {"label": "Topography", "path": "/topography"},
]
# About sub-pages
ABOUT_NAV = [
    {"label": "Overview", "path": "/about"},
    {"label": "Cross-Sectional fsQCA", "path": "/about/cross-sectional"},
    {"label": "Categorical fsQCA", "path": "/about/categorical"},
    {"label": "Configurational Topography", "path": "/about/topography"},
]

# Output targets that callbacks write to must exist in the layout at all times (Dash requirement).
# Visibility is toggled via className (Bootstrap d-none / d-block) so content shows on the right page.
app.layout = html.Div([
    dcc.Store(id='analysis-mode', data=None),
    dcc.Store(id='uploaded-files', data=[]),
    dcc.Store(id='pending-categorical-files', data=[]),  # list of {path, filename} after multi-file upload; cleared when Add files
    dcc.Store(id='categorical-analysis-name', data=''),  # optional user-defined name for categorical analysis
    dcc.Store(id='categorical-recent-ids', data=[]),  # list of run_id for categorical; filled when on /categorical
    dcc.Store(id='model-spec', data=None),
    dcc.Store(id='tt-build-dir', data=None),
    dcc.Store(id='current-run-id', data=None),
    dcc.Store(id='step-output-visible', data=None),  # 'tt' | 'run' | 'results' — drives which wrapper is visible
    dcc.Store(id='topography-settings', data={'method': 'weighted_euclidean', 'label_col': None, 'categorical': False, 'label_col_by_year': {}, 'view_mode': 'single_year', 'selected_year_index': 0}),
    dcc.Store(id='topography-details-by-year', data={}),  # { year_or "_": { columns, data, match_col_original, match_col_details, hover_columns } }
    dcc.Store(id='topography-prefs-dirty', data=None),  # set when we persist prefs to run dir (no UI)
    dcc.Store(id='recent-operations-list', data=[]),
    dcc.Store(id='categorical-analytics-data', data=None),  # when categorical: list of {year, run_dir} for slider callback
    dcc.Store(id='descriptives-files-snapshot', data=None),  # snapshot of uploaded-files; set on upload so descriptives always has data
    dcc.Store(id='descriptives-page-files', data=None),  # files captured when navigating to /descriptives (ensures dropdown has data)
    dcc.Store(id='cross-sectional-files', data=None),  # stable copy for cross-sectional; only set by handle_upload, clear by Remove/mode switch
    dcc.Store(id='categorical-files-sealed', data=None),  # copy of categorical files when Add files clicked; never modified by Remove (avoids loss)
    dcc.Location(id='url', refresh=False),
    # Top navigation panel — Home, About
    html.Nav([
        html.Div(id='nav-links-container', className="container d-flex flex-wrap align-items-center py-2"),
    ], className="bg-light border-bottom shadow-sm", style={"minHeight": "48px"}),
    # Step ribbon — 6 steps + Topography; shown only when analysis mode is set
    html.Div(id='step-ribbon-container', style={"display": "none"}, className="border-bottom"),
    # Recent operations (Option 1 on Data page): condensed dropdown; shown only on Data page
    html.Div(
        id="recent-operations-block",
        style={"display": "none"},
        className="container mt-4",
        children=[
            html.Div([
                html.H5("Option 1: Resume a recent operation", className="mb-2"),
                html.Div(id="recent-operations-container", className="mb-2"),
            ], className="border rounded p-3 bg-light mb-4"),
        ],
    ),
    html.Div(id='page-content'),
    # Topography setup (always in layout so callbacks have valid Outputs; visibility when /topography)
    html.Div(
        id="topography-setup-wrapper",
        style={"display": "none"},
        className="container mt-4",
        children=[
            html.H3("Configurational Topography", className="mb-4"),
            html.P(
                "Map cases and parsimonious configurations in a 2D space. "
                "Cases are colored by distance to the nearest configuration. "
                "On the next page you can choose how proximity is computed.",
                className="text-muted mb-3",
            ),
            html.Div([
                html.H6("Proximity approaches (select on plot page)", className="mb-2"),
                html.Ul([
                    html.Li([html.Strong("Distance-based: "), "Weighted Euclidean — normalized distance over active terms; closeness = 1/(1+D)."]),
                    html.Li([html.Strong("Set-theoretic: "), "Fuzzy membership — min or product t-norm over present/absent term membership."]),
                    html.Li([html.Strong("Vector similarity: "), "Cosine similarity over active terms, mapped to [0,1]."]),
                ], className="small text-muted mb-4"),
            ]),
            html.Div(id="topography-setup-content", className="mb-4"),
            html.Div(id="topography-setup-label-dropdown"),
            html.Div([
                dcc.Link(
                    dbc.Button("View Topography", color="primary", size="lg", id="btn-topography-view"),
                    href="/topography/plot",
                ),
            ], className="mt-4"),
        ],
    ),
    # Categorical data page: optional analysis name, years input, list and Next button (always in layout; visibility when /data + categorical)
    # input-years-long must exist in layout for callback State; shown in data-preview-long flow via handle_categorical_upload
    html.Div(
        id='categorical-data-outputs',
        style={'display': 'none'},
        className="container mt-4",
        children=[
            html.Div([
                html.Label("Analysis name (optional)", className="form-label text-muted small"),
                dcc.Input(id="categorical-analysis-name-input", type="text", placeholder="e.g. Salary model 2015–2019", className="form-control form-control-sm", style={"maxWidth": "320px"}),
            ], className="mb-3"),
            html.Div([
                html.Label("Category value for each pending file (one per line, same order as files above; e.g. years, regions, waves):", className="form-label small", id="label-years-long"),
                dcc.Textarea(
                    id="input-years-long",
                    placeholder="2015\n2016\nNorth\nSouth\n...",
                    rows=5,
                    className="form-control form-control-sm",
                    style={"maxWidth": "200px", "fontFamily": "monospace"},
                ),
                dbc.Button("Add files", id="btn-add-files", color="primary", className="mt-2"),
            ], className="mb-3", id="years-input-wrapper-long"),
            html.H6("Files added (by category value)", className="mb-2"),
            html.Div(id='uploaded-files-list'),
            dbc.Button("Next: Descriptive statistics", id='btn-data-next-long', color="primary", className="mt-3", disabled=True),
        ],
    ),
    # Cross-sectional data: upload, Remove, preview, Next (always in layout so upload never unmounts)
    html.Div(
        id='cross-sectional-data-outputs',
        style={'display': 'none'},
        className="container mt-4",
        children=[
            html.H5("Option 2: Upload new data", className="mb-2"),
            dcc.Upload(
                id='upload-data',
                children=html.Div(['Drag and Drop or ', html.A('Select CSV File')]),
                style={'width': '100%', 'height': '60px', 'lineHeight': '60px', 'borderWidth': '1px', 'borderStyle': 'dashed', 'borderRadius': '5px', 'textAlign': 'center', 'margin': '10px'},
                multiple=False
            ),
            html.Div(id='cross-sectional-remove-ui', className="mt-2 mb-0"),
            html.Div(id='upload-status', className="mt-3"),
            html.Div(id='data-preview', className="mt-4"),
            dbc.Button("Next: Descriptive statistics", id="btn-data-next", color="primary", className="mt-4", disabled=True),
        ],
    ),
    # Step 2: Descriptive statistics (optional); visible only on /descriptives
    html.Div(
        id='descriptives-step-wrapper',
        style={'display': 'none'},
        className="container mt-4",
        children=[
            html.H4("Descriptive Statistics (optional)", className="mb-3"),
            html.P("Select variables and generate descriptive statistics. You can skip this step and go to Variables.", className="text-muted small mb-3"),
            html.Div([
                html.Label("Variables for descriptive statistics:", className="fw-bold"),
                dcc.Dropdown(id='desc-var-select', multi=True, placeholder="Select variables..."),
                dbc.Button("Generate descriptive stats", id='btn-generate-desc-stats', color="outline-primary", size="sm", className="mt-2"),
            ], className="mb-4"),
            html.Div(id='desc-stats-output', className="mb-4"),
            html.H5("Scatter plot (optional)", className="mb-2 mt-4"),
            html.Div([
                html.Div([
                    html.Label("X axis:", className="me-2"),
                    dcc.Dropdown(id='desc-plot-x', placeholder="Select X variable..."),
                ], className="d-inline-block me-3"),
                html.Div([
                    html.Label("Y axis:", className="me-2"),
                    dcc.Dropdown(id='desc-plot-y', placeholder="Select Y variable..."),
                ], className="d-inline-block me-3"),
                html.Div(id='desc-plot-year-wrapper', className="d-inline-block me-3", children=[
                    html.Label("Year:", className="me-2"),
                    dcc.Dropdown(id='desc-plot-year', placeholder="Year..."),
                ]),
                dbc.Button("Generate plot", id='btn-generate-desc-plot', color="outline-secondary", size="sm", className="mt-2"),
            ], className="mb-2"),
            html.Div(id='desc-plot-output', className="mb-4"),
        ],
    ),
    # Step 3: Truth table — always in layout so callback has valid Outputs; visibility set directly from pathname
    # dcc.Loading shows a spinner while the build callback runs, so user never sees stale table from a previous spec
    html.Div(id='tt-output-wrapper', style={'display': 'none'}, className="container mt-4", children=[
        html.Div(id='tt-loading', className="mb-3"),
        html.Div(id='tt-status', className="mb-3"),
        dcc.Loading(html.Div(id='tt-table', className="mb-4"), type="circle", fullscreen=False),
        html.Div(dcc.Link("To rebuild: go to Variables and click Next", href="/variables", className="text-muted"), className="mt-2 mb-2"),
    ]),
    # Step 5: Run analysis output (visibility via style); dcc.Loading shows spinner while run callback executes
    html.Div(id='run-output-wrapper', style={'display': 'none'}, className="container mt-4", children=[
        dbc.Button("Execute analysis", id='btn-run', color="success", size="lg", className="mb-3"),
        html.Div(id='run-loading', className="mb-3"),
        dcc.Loading(html.Div(id='run-status', className="mb-4"), type="circle", fullscreen=False),
        html.Div(id='run-progress', className="mt-4"),
        html.Div(id='run-results-link', className="mt-4"),
    ]),
    # Step 6: Results output (visibility via style)
    html.Div(id='results-output-wrapper', style={'display': 'none'}, className="container mt-4", children=[
        html.Div([
            dbc.Button("Load results", id='btn-load-results', color="primary", className="mb-3 me-2"),
            dbc.Button("Export as HTML", id='btn-export-results-html', color="outline-secondary", className="mb-3"),
            dcc.Download(id="results-export-download"),
        ], className="mb-3"),
        html.Div(id='results-content'),
        html.Div(id='results-tables'),
        html.Div([
            html.Details([
                html.Summary("Validation — view R output files", style={"cursor": "pointer", "fontWeight": "bold", "marginTop": "1.5rem"}),
                html.Div(id='raw-r-output', className="mt-3")
            ], className="border rounded p-3 bg-light")
        ], className="mt-4"),
    ]),
    # Variables step: dropdowns and button (always in layout so callbacks have valid Outputs; visible on /variables only)
    html.Div(
        id='variables-step-wrapper',
        style={'display': 'none'},
        className="container mt-4",
        children=[
            html.Div([html.Label("Outcome variable:", className="fw-bold"), dcc.Dropdown(id='dropdown-outcome', placeholder="Select outcome...")], className="mb-3"),
            dbc.Checklist(id='check-negate-outcome', options=[{"label": "Negate outcome (analyse ~Y)", "value": "negate"}], value=[], className="mb-3"),
            html.Div([html.Label("Condition variables (predictors):", className="fw-bold"), dcc.Dropdown(id='dropdown-conditions', multi=True, placeholder="Select conditions...")], className="mb-3"),
            dbc.Button("Next: Build truth table", id="btn-variables-next", color="primary", className="mt-3"),
        ],
    ),
    # Variables page: categorical column notice (visible on /variables only)
    html.Div(id='variables-column-notice', style={'display': 'none'}, className="container mt-2"),
    # Categorical page outputs (always in layout so callbacks have valid Outputs; visibility when /categorical)
    html.Div(
        id='categorical-outputs-wrapper',
        style={'display': 'none'},
        className="container mt-4",
        children=[
            html.Div(id='categorical-content'),
            html.Div(id='categorical-table'),
            html.Div(id='robustness-scores'),
        ],
    ),
    # Footer: license and copyright
    html.Footer([
        html.Hr(className="my-4"),
        html.Div([
            html.P("fsQCA IDE is open source under the MIT License.", className="text-muted small mb-1"),
            html.P(
                ["Copyright (c) 2026 ", html.A("Akshat Lakhiwal", href="https://www.akshatlakhiwal.com/", target="_blank", rel="noopener noreferrer", className="text-decoration-none")],
                className="text-muted small mb-0"
            ),
        ], className="container text-center py-3"),
    ], className="bg-light border-top mt-5"),
])


def create_entry_page():
    """Home: two analysis type cards. Click Cross-sectional or Categorical → go to Data page."""
    return html.Div([
        html.H2(APP_NAME, className="text-center mb-4"),
        html.Hr(),
        html.Div([
            html.H4("Select Analysis Type", className="text-center mb-4"),
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H5("Cross-Sectional fsQCA", className="card-title"),
                            html.P("Single dataset, single analysis. Suitable for one-time analyses or robustness checks."),
                            dbc.Button("Select", id="btn-cross-sectional", color="primary", size="lg", className="w-100")
                        ])
                    ], className="mb-3")
                ], width=6),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H5("Categorical fsQCA", className="card-title"),
                            html.P("Multiple datasets (one file per category value: e.g. year, region, wave). Same model across slices; compare parsimonious solutions across the categorical dimension."),
                            dbc.Button("Select", id="btn-categorical", color="primary", size="lg", className="w-100")
                        ])
                    ], className="mb-3")
                ], width=6)
            ])
        ], className="container mt-5")
    ])


def create_data_page(mode):
    if mode == "cross_sectional":
        return html.Div([
            html.H3("1. Load Data", className="mb-4"),
            html.P("Cross-sectional: Upload one CSV dataset. The same file is used for the truth table and the QCA run.", className="text-muted mb-3"),
            # Upload UI is in cross-sectional-data-outputs (persistent layout) so it never unmounts
        ], className="container mt-4")
    else:
        return html.Div([
                html.H3("1. Load Data (one file per category value)", className="mb-4"),
                html.P("Categorical: Upload multiple CSV files—one per value of your categorical dimension (e.g. 2018, 2019 or North, South). Enter that value for each file, then click \"Add files\". The same outcome and conditions apply to every slice.", className="text-muted mb-3"),
                html.H5("Option 2: Upload new data", className="mb-2"),
            html.P("Select or drag multiple CSV files. Enter the category value for each file (one per line in the box below), then click \"Add files\". The list and Next button appear further below.", className="text-muted small mb-3"),
            dcc.Upload(
                id='upload-data-long',
                children=html.Div(['Drag and Drop or ', html.A('Select Multiple CSV Files')]),
                style={'width': '100%', 'height': '60px', 'lineHeight': '60px', 'borderWidth': '1px', 'borderStyle': 'dashed', 'borderRadius': '5px', 'textAlign': 'center', 'margin': '10px'},
                multiple=True
            ),
            html.Div(id='data-preview-long', className="mt-4"),
        ], className="container mt-4")


def create_descriptives_page(mode=None):
    """Step 2: Descriptive statistics (optional). UI in descriptives-step-wrapper; this page shows title and Next button."""
    if mode == "categorical":
        desc = "Categorical: Descriptive stats are generated per slice (category value) in separate tables. The scatter plot allows selecting which slice to plot."
    else:
        desc = "Cross-sectional: View descriptive statistics for selected variables and an optional X/Y scatter plot. All optional—you can skip to Variables."
    return html.Div([
        html.H3("2. Descriptive statistics (optional)", className="mb-4"),
        html.P(desc, className="text-muted"),
        dbc.Button("Next: Select outcome & conditions", id='btn-descriptives-next', color="primary", className="mt-4"),
    ], className="container mt-4")


def create_variables_page(mode=None):
    """Step 3: Title and intro only; dropdowns and button live in variables-step-wrapper in layout."""
    if mode == "categorical":
        desc = "Categorical: Select outcome and conditions. Only variables present in all uploaded files are shown so the same model applies to every slice (category value)."
    else:
        desc = "Cross-sectional: Choose the outcome variable and the causal conditions (predictors) for the analysis."
    return html.Div([
        html.H3("3. Select outcome and conditions", className="mb-4"),
        html.P(desc, className="text-muted"),
    ], className="container mt-4")


def create_truth_table_page(mode=None):
    """Step 4: Truth table — table/status in tt-output-wrapper below; this page has title and Next."""
    if mode == "categorical":
        desc = "Categorical: This page generates one truth table per slice (category value). Each slice's table appears in an expandable section below. The same thresholds and model apply to every slice."
    else:
        desc = "Cross-sectional: Build the truth table to see raw consistency, frequency (n), and PRI per configuration. Then set thresholds and run the algorithm. The table appears in the section below."
    return html.Div([
        html.H3("4. Truth table", className="mb-4"),
        html.P(desc, className="text-muted"),
        html.P("The table(s) are built automatically when you open this page.", className="text-muted mb-2"),
        dbc.Button("Next: Set parameters (frequency, consistency)", id="btn-tt-next", color="primary", className="mt-2"),
    ], className="container mt-4")


def create_parameters_page(mode=None):
    """Step 5: Set frequency, consistency threshold, remainders, solution type."""
    if mode == "categorical":
        desc = "Categorical: Set frequency and consistency thresholds. The same parameters are applied to every slice's run."
    else:
        desc = "Cross-sectional: Set the frequency and consistency thresholds, then run the minimization."
    return html.Div([
        html.H3("5. Set parameters", className="mb-4"),
        html.P(desc, className="text-muted"),
        html.Div([html.Label("Consistency threshold (incl.cut):", className="fw-bold"), dcc.Slider(id='slider-incl-cut', min=0, max=1, step=0.01, value=0.8, marks={i/10: str(i/10) for i in range(0, 11, 2)})], className="mb-3"),
        html.Div([
            html.Label("Frequency threshold (n.cut):", className="fw-bold"),
            html.P("Min. number of cases per configuration (set to 0 to include all).", className="text-muted small"),
            dcc.Slider(id='slider-n-cut', min=0, max=500, step=1, value=1, marks={0: "0", 1: "1", 5: "5", 10: "10", 50: "50", 100: "100", 500: "500"})
        ], className="mb-3"),
        html.Div([
            html.Label("PRI cutoff (optional):", className="fw-bold"),
            html.P("Set to 0 to code outcome by consistency only. Higher values require both consistency and PRI above cutoff (can yield no positive configurations).", className="text-muted small"),
            dcc.Slider(id='slider-pri-cut', min=0, max=1, step=0.01, value=0, marks={0: "0", 0.5: "0.5", 1: "1"})
        ], className="mb-3"),
        dbc.Checklist(
            id='check-remainders',
            options=[{"label": "Include logical remainders (complete truth table) — recommended for parsimonious solution", "value": "include"}],
            value=["include"],
            className="mb-3"
        ),
        html.Hr(), html.H5("Solution type", className="mb-2"),
        dcc.RadioItems(id='radio-solution-type', options=[
            {"label": "All (Complex, Parsimonious, Intermediate)", "value": "all"},
            {"label": "Complex only", "value": "complex"},
            {"label": "Parsimonious only", "value": "parsimonious"},
            {"label": "Intermediate only", "value": "intermediate"}
        ], value="all"),
        html.Hr(), html.H5("Necessity analysis (results page)", className="mb-2"),
        html.P("A condition X is necessary for outcome Y if Y⊆X (whenever Y is high, X is high). Thresholds below flag conditions in the necessity table.", className="text-muted small mb-2"),
        html.Div([
            html.Label("Necessity consistency threshold (default 0.90):", className="fw-bold"),
            dcc.Input(id="input-nec-cons", type="number", min=0, max=1, step=0.01, value=0.90, style={"width": "5rem"}),
        ], className="mb-2"),
        html.Div([
            html.Label("Necessity coverage threshold (min., default 0.10):", className="fw-bold"),
            dcc.Input(id="input-nec-cov", type="number", min=0, max=1, step=0.01, value=0.10, style={"width": "5rem"}),
        ], className="mb-3"),
        html.Div(id='directional-expectations', className="mt-3"),
        dbc.Button("Next: Run analysis", id="btn-parameters-next", color="primary", className="mt-4")
    ], className="container mt-4")


def create_run_page(mode=None):
    """Run page; status, progress and link are in run-output-wrapper in main layout."""
    if mode == "categorical":
        desc = "Categorical: Click \"Execute analysis\" to run one QCA per category value. Results are combined on the Results page (aggregate table and per-slice expandable sections)."
    else:
        desc = "Cross-sectional: Click \"Execute analysis\" below to run the QCA minimization. Status and the \"View Results\" link appear in the same section."
    return html.Div([
        html.H3("5. Run analysis", className="mb-4"),
        html.P(desc, className="text-muted mb-3"),
    ], className="container mt-4")


def create_results_page(mode=None):
    """Results page; content, tables and raw output are in results-output-wrapper in main layout."""
    if mode == "categorical":
        desc = "Categorical: View the aggregate table (which configurations appear in which slices) and expand each slice for full solution tables and truth table. Click \"Load results\" to load the latest run."
    else:
        desc = "Cross-sectional: View solution tables and truth table for the latest run. Click \"Load results\" below, or they load when you open this page after running analysis."
    return html.Div([
        html.H3("6. Results", className="mb-4"),
        html.P(desc, className="text-muted mb-3"),
        html.Div([
            dcc.Link(
                dbc.Button("Configurational Topography →", color="secondary", outline=True, size="sm", className="me-2"),
                href="/topography",
            ),
            html.Span("Optional: map cases to parsimonious configurations in 2D.", className="text-muted small"),
        ], className="mb-3"),
    ], className="container mt-4")


def create_categorical_page():
    """Title and intro only; categorical-content, categorical-table, robustness-scores live in categorical-outputs-wrapper in layout."""
    return html.Div([
        html.H3("Categorical Comparison", className="mb-4"),
        html.P("Compare parsimonious solutions and fit measures across category values. Load a categorical run from the Results page, or open a recent run below.", className="text-muted mb-3"),
    ], className="container mt-4")


# --- About pages: distinct styling (dark sidebar, light content) ---
ABOUT_STYLE = {
    "minHeight": "100%",
    "background": "linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%)",
    "color": "#e8e8e8",
    "padding": "2rem 0",
}
ABOUT_CARD_STYLE = {"backgroundColor": "rgba(255,255,255,0.95)", "color": "#1a1a2e", "border": "none", "boxShadow": "0 4px 12px rgba(0,0,0,0.15)"}


def _about_layout(title, sub_nav_active, children):
    """Common About layout: title, sub-nav, content. sub_nav_active = path like '/about/cross-sectional'."""
    sub_links = []
    for item in ABOUT_NAV:
        is_active = (item["path"] == sub_nav_active) or (sub_nav_active == "/about" and item["path"] == "/about")
        cls = "list-group-item list-group-item-action active" if is_active else "list-group-item list-group-item-action"
        sub_links.append(dcc.Link(item["label"], href=item["path"], className=cls))
    sidebar = html.Div([
        html.H5("About fsQCA IDE", className="mb-3", style={"color": "#fff"}),
        html.Div(sub_links, className="list-group"),
    ], className="col-md-3 mb-4")
    content = html.Div(children, className="col-md-9")
    return html.Div([
        html.Div([
            html.H2(title, className="mb-4", style={"color": "#fff", "fontWeight": "300"}),
            html.Div([sidebar, content], className="row"),
        ], className="container"),
    ], style=ABOUT_STYLE)


def create_about_overview():
    """About home: app overview and brief technical documentation."""
    content = [
        html.Div([
            html.H4("Overview", className="mb-3"),
            html.P([
                "fsQCA IDE is an open-source integrated development environment for conducting ",
                html.Strong("fuzzy-set Qualitative Comparative Analysis (fsQCA)"),
                ". It provides an easy-to-use graphical interface that guides users through the full fsQCA workflow, from data loading through calibration, truth-table construction, parameter setting, and solution minimization."
            ], className="mb-3"),
            html.P("The application combines configurational topography (visualizing cases and solution configurations in 2D or 3D), categorical comparison with rich post-estimation analytics, and standard fsQCA output (complex, parsimonious, and intermediate solutions).", className="mb-4"),
        ], className="card card-body mb-4", style=ABOUT_CARD_STYLE),
        html.Div([
            html.H4("Technical Documentation", className="mb-3"),
            html.H6("Architecture", className="mt-3"),
            html.P("Client–server application running locally. The interface is built with Dash (Python) and dash-bootstrap-components. State is held in Dash stores and the file system (uploaded data, timestamped run directories).", className="mb-2"),
            html.H6("Analysis Engine", className="mt-3"),
            html.P("Core computations are performed by R scripts in the engine/ directory. The main entry point is run_qca.R, which uses the R package QCA for truth tables and minimization. Helper modules include calibration.R, minimization.R, and build_truth_table.R.", className="mb-2"),
            html.H6("Run Structure", className="mt-3"),
            html.P("Each execution creates a timestamped directory under runs/. Inside: spec.json, truth_table.csv, complex.csv, parsimonious.csv, intermediate.csv, solutions.json, results.json, fit_metrics.json, and logs.txt. Optional topography_prefs.json stores label and details-file settings.", className="mb-2"),
            html.H6("Dependencies", className="mt-3"),
            html.P("Python: Dash, dash-bootstrap-components, pandas, numpy, scikit-learn, scipy, plotly. R: QCA, jsonlite.", className="mb-0"),
        ], className="card card-body mb-4", style=ABOUT_CARD_STYLE),
    ]
    return _about_layout("About fsQCA IDE", "/about", content)


def create_about_cross_sectional():
    """About cross-sectional analysis: post-estimation and analyses."""
    content = [
        html.Div([
            html.H4("Cross-Sectional fsQCA", className="mb-3"),
            html.P("Single dataset, single analysis. The workflow: (1) Load data, (2) Select outcome and conditions, (3) Build truth table, (4) Set parameters, (5) Run minimization, (6) View results.", className="mb-4"),
            html.H5("Solution Outputs", className="mb-2"),
            html.Ul([
                html.Li([html.Strong("Complex solution: "), "Only observed configurations, no logical remainders."]),
                html.Li([html.Strong("Parsimonious solution: "), "Logical remainders included to maximize simplification (counterfactuals allowed)."]),
                html.Li([html.Strong("Intermediate solution: "), "Remainders included subject to directional expectations (theory-guided counterfactuals)."]),
            ], className="mb-4"),
            html.H5("Post-Estimation Diagnostics", className="mb-2"),
            html.Ul([
                html.Li([html.Strong("Solution table: "), "Raw coverage, unique coverage, consistency per parsimonious configuration."]),
                html.Li([html.Strong("Core vs peripheral: "), "Conditions present in both parsimonious and intermediate = core; only in intermediate = peripheral."]),
                html.Li([html.Strong("Necessity analysis: "), "Consistency and coverage per condition and ~condition; configurable thresholds; Necessary? flag. A condition X is necessary for Y if whenever Y is high, X is high."]),
                html.Li([html.Strong("Configurational interpretation: "), "Predictor roles (Recurring Core, Role Shifting, Contextual, Irrelevant) and supporting configurations."]),
                html.Li([html.Strong("Pathway fragility: "), "Leave-one-condition-out coverage drop per configuration and per condition. High fragility = structurally critical ingredient."]),
                html.Li([html.Strong("Truth table: "), "Raw consistency, frequency (number of cases), PRI (Proportional Reduction in Inconsistency), and outcome code (OUT) for reference."]),
            ], className="mb-0"),
        ], className="card card-body mb-4", style=ABOUT_CARD_STYLE),
    ]
    return _about_layout("Cross-Sectional Analysis", "/about/cross-sectional", content)


def create_about_categorical():
    """About categorical analysis: analytics and post-estimation."""
    content = [
        html.Div([
            html.H4("Categorical fsQCA", className="mb-3"),
            html.P("Multiple datasets (one per category value), same model across slices. The dimension is user-defined—often calendar year, but also region, wave, cohort, or any mutually exclusive grouping. Compare parsimonious solutions with aggregate tables, necessity scores by slice, and dedicated categorical analytics.", className="mb-4"),
            html.H5("Aggregate Results", className="mb-2"),
            html.Ul([
                html.Li("Configurations by slice: which parsimonious configurations appear for which category values."),
                html.Li("Necessity consistency and coverage by slice: tables and line charts (x-axis follows your category ordering)."),
                html.Li("Core and peripheral conditions by slice."),
            ], className="mb-4"),
            html.H5("Categorical Analytics", className="mb-2"),
            html.Ul([
                html.Li([html.Strong("Solution stability: "), "Slice-to-slice configuration similarity; config-to-config best match (Jaccard on signed condition sets)."]),
                html.Li([html.Strong("Dominance concentration: "), "Gini coefficient, Herfindahl–Hirschman Index (HHI), and dominant share per slice (distribution of raw coverage across configurations)."]),
                html.Li([html.Strong("Outcome-threshold necessity: "), "Tables per outcome threshold τ (tau); customizable plot of necessity consistency across slices for selected variables."]),
                html.Li([html.Strong("Substitution mapping: "), "Top literal pairs by substitution score (co-occurrence vs expected under independence)."]),
                html.Li([html.Strong("Constraint tightening: "), "Necessary-condition count and constraint strength per slice with adjustable necessity threshold."]),
                html.Li([html.Strong("Causal phase transitions: "), "Candidate breakpoints between adjacent slices from stability and indicator changes (e.g. useful when the dimension is time)."]),
            ], className="mb-4"),
            html.P("Per-slice expandable blocks provide full solution tables, core/peripheral, necessity, interpretation, pathway fragility, and truth table for each category value.", className="mb-0"),
        ], className="card card-body mb-4", style=ABOUT_CARD_STYLE),
    ]
    return _about_layout("Categorical Analysis", "/about/categorical", content)


def create_about_topography():
    """About configurational topography: features and methods."""
    content = [
        html.Div([
            html.H4("Configurational Topography", className="mb-3"),
            html.P("Map cases and parsimonious solution configurations in a 2D or 3D space. Cases are colored by distance to the nearest configuration. Proximity is computed in the original predictor space; visualization uses Principal Component Analysis (PCA) embedding.", className="mb-4"),
            html.H5("Proximity Methods", className="mb-2"),
            html.Ul([
                html.Li([html.Strong("Weighted Euclidean: "), "Normalized distance over active conditions; closeness = 1/(1+D)."]),
                html.Li([html.Strong("Fuzzy membership (min): "), "Set-theoretic; min over active conditions."]),
                html.Li([html.Strong("Fuzzy membership (product): "), "Same contributions, product t-norm."]),
                html.Li([html.Strong("Cosine: "), "Cosine similarity over active conditions; closeness mapped to [0,1]."]),
            ], className="mb-4"),
            html.H5("Visualization Features", className="mb-2"),
            html.Ul([
                html.Li("2D and 3D views via Principal Component Analysis (PCA), using the first principal component (PC1), second (PC2), or first three (PC1–PC2–PC3)."),
                html.Li("Closeness encoded by marker opacity, size, or border thickness."),
                html.Li("Optional margin (distance to second-nearest minus nearest) dims ambiguous cases."),
                html.Li("Voronoi regions in the embedded space (filled or boundary only)."),
                html.Li("Convex hulls by configuration (translucent polygons around assigned cases)."),
                html.Li("Configuration markers as diamonds (C1, C2, …); tooltips with label, nearest config, closeness, distances."),
                html.Li("Optional details file (Comma-Separated Values, CSV) matched by key column to add extra hover columns."),
            ], className="mb-4"),
            html.H5("Categorical Topography", className="mb-2"),
            html.P("For categorical runs: view topography for a single year (slider) or all years on one plot (shape = year, color = nearest config). Label column and details file can be set per year.", className="mb-0"),
        ], className="card card-body mb-4", style=ABOUT_CARD_STYLE),
    ]
    return _about_layout("Topographic Analysis", "/about/topography", content)


def create_topography_setup_page():
    """First topography page: describe approaches and ask for case label column; link to plot page."""
    return html.Div([
        html.H3("Configurational Topography", className="mb-4"),
        html.P(
            "Map cases and parsimonious configurations in a 2D space. "
            "Cases are colored by distance to the nearest configuration. "
            "On the next page you can choose how proximity is computed.",
            className="text-muted mb-3",
        ),
        html.Div([
            html.H6("Proximity approaches (select on plot page)", className="mb-2"),
            html.Ul([
                html.Li([html.Strong("Distance-based: "), "Weighted Euclidean — normalized distance over active terms; closeness = 1/(1+D)."]),
                html.Li([html.Strong("Set-theoretic: "), "Fuzzy membership — min or product t-norm over present/absent term membership."]),
                html.Li([html.Strong("Vector similarity: "), "Cosine similarity over active terms, mapped to [0,1]."]),
            ], className="small text-muted mb-4"),
        ]),
        html.Div(id="topography-setup-content", className="mb-4"),
        html.Div(id="topography-setup-label-dropdown"),
        html.Div([
            dcc.Link(
                dbc.Button("View Topography", color="primary", size="lg", id="btn-topography-view"),
                href="/topography/plot",
            ),
        ], className="mt-4"),
    ], className="container mt-4")


def create_topography_plot_page():
    """Second topography page: proximity method, threshold, toggle, and 2D plot."""
    return html.Div([
        html.H3("Configurational Topography", className="mb-3"),
        html.Div([
            dbc.Row([
                dbc.Col([
                    html.Label("Proximity method", className="fw-bold small"),
                    dcc.Dropdown(
                        id="topography-method",
                        options=[
                            {"label": "Weighted Euclidean", "value": "weighted_euclidean"},
                            {"label": "Fuzzy (min t-norm)", "value": "fuzzy_min"},
                            {"label": "Fuzzy (product t-norm)", "value": "fuzzy_product"},
                            {"label": "Cosine similarity", "value": "cosine"},
                        ],
                        value="fuzzy_min",
                        clearable=False,
                        style={"minWidth": "200px"},
                    ),
                ], width=12, md=4),
                dbc.Col([
                    html.Label("Assignment threshold", className="fw-bold small"),
                    dcc.Slider(
                        id="topography-threshold",
                        min=0,
                        max=1,
                        step=0.05,
                        value=0.5,
                        marks={0: "0", 0.5: "0.5", 1: "1"},
                        tooltip={"placement": "bottom"},
                    ),
                    html.P("Only cases with closeness to nearest config ≥ this value are shown on the plot.", className="text-muted small mb-0 mt-1"),
                ], width=12, md=4),
                dbc.Col([
                    html.Label("Color mode", className="fw-bold small"),
                    dcc.RadioItems(
                        id="topography-color-mode",
                        options=[
                            {"label": " By nearest config (discrete colors)", "value": "nearest"},
                            {"label": " Show all config proximity (tooltips)", "value": "all"},
                        ],
                        value="nearest",
                        className="mb-0",
                    ),
                ], width=12, md=4),
            ], className="align-items-end mb-3 g-3"),
            dbc.Row([
                dbc.Col([
                    html.Label("Configuration centers", className="fw-bold small"),
                    dcc.Dropdown(
                        id="topography-center-mode",
                        options=[
                            {"label": "Ideal (1/0 per condition: present=1, absent=0)", "value": "ideal"},
                            {"label": "Empirical (weighted average of matching cases)", "value": "empirical"},
                        ],
                        value="empirical",
                        clearable=False,
                        style={"minWidth": "280px"},
                    ),
                ], width=12, md=4),
            ], className="align-items-end mb-3 g-3"),
            dbc.Row([
                dbc.Col([
                    html.Label("View", className="fw-bold small"),
                    dcc.RadioItems(
                        id="topography-2d-3d",
                        options=[
                            {"label": " 2D", "value": "2d"},
                            {"label": " 3D (rotate)", "value": "3d"},
                        ],
                        value="2d",
                        className="mb-0",
                    ),
                ], width=12, md=2),
                dbc.Col([
                    html.Label("Closeness encoding", className="fw-bold small"),
                    dcc.Dropdown(
                        id="topography-closeness-encoding",
                        options=[
                            {"label": "Marker opacity", "value": "opacity"},
                            {"label": "Marker size", "value": "size"},
                            {"label": "Border thickness", "value": "border"},
                        ],
                        value="opacity",
                        clearable=False,
                        style={"minWidth": "140px"},
                    ),
                ], width=12, md=2),
                dbc.Col([
                    html.Label("Voronoi", className="fw-bold small"),
                    dbc.Checklist(
                        id="topography-show-voronoi",
                        options=[{"label": " Show Voronoi regions", "value": "voronoi"}],
                        value=[],
                        className="mb-0",
                    ),
                ], width=12, md=2),
                dbc.Col([
                    html.Label("Voronoi style", className="fw-bold small"),
                    dcc.RadioItems(
                        id="topography-voronoi-style",
                        options=[
                            {"label": " Boundaries only", "value": "boundaries"},
                            {"label": " Filled regions", "value": "filled"},
                        ],
                        value="boundaries",
                        className="mb-0 small",
                    ),
                ], width=12, md=2),
                dbc.Col([
                    html.Label("Hulls", className="fw-bold small"),
                    dbc.Checklist(
                        id="topography-show-hulls",
                        options=[{"label": " Show hulls by config", "value": "hulls"}],
                        value=[],
                        className="mb-0",
                    ),
                ], width=12, md=2),
                dbc.Col([
                    html.Label("Margin", className="fw-bold small"),
                    dbc.Checklist(
                        id="topography-show-margin",
                        options=[{"label": " Dim ambiguous (low margin)", "value": "margin"}],
                        value=[],
                        className="mb-0",
                    ),
                ], width=12, md=2),
            ], className="align-items-end mb-2 g-2"),
        ], className="border rounded p-3 bg-light mb-4"),
        html.Div(id="topography-categorical-wrapper", className="mb-4", style={"display": "none"}, children=[
            html.H6("Categorical view", className="mb-2"),
            html.Div([
                html.Label("View mode", className="fw-bold small me-2"),
                dcc.RadioItems(
                    id="topography-view-mode",
                    options=[
                        {"label": " Single year (change year with slider)", "value": "single_year"},
                        {"label": " All years on one plot (shapes = year, color = nearest config)", "value": "all_years"},
                    ],
                    value="single_year",
                    className="d-inline-flex flex-wrap gap-3",
                    style={"marginBottom": "0.5rem"},
                ),
            ]),
            html.Div(id="topography-year-slider-container", children=[
                html.Label("Year", className="fw-bold small"),
                dcc.Slider(id="topography-year-slider", min=0, max=1, value=0, marks={0: "—"}, tooltip={"placement": "bottom"}),
            ], className="mt-2"),
        ]),
        html.Div(id="topography-config-definitions", className="mb-3"),
        html.Div([
            html.H6("Plot terms", className="mb-2"),
            html.Ul([
                html.Li([
                    html.Strong("Color: "),
                    "Discrete color = nearest configuration (C1, C2, …). Same config, same color."
                ], className="small"),
                html.Li([
                    html.Strong("Closeness encoding: "),
                    "Marker opacity, size, or border thickness = how close the case is to its nearest config (opacity/size/border toggle above)."
                ], className="small"),
                html.Li([
                    html.Strong("Margin: "),
                    "Assignment confidence = closeness to nearest minus closeness to 2nd (higher = clearer assignment). Optional \"Dim ambiguous\" shows low-margin cases dimmer."
                ], className="small"),
                html.Li([
                    html.Strong("Voronoi: "),
                    "Optional regions or boundaries in the embedded 2D space (computed from embedding; true proximity is in predictor space)."
                ], className="small"),
                html.Li([
                    html.Strong("Hulls: "),
                    "Optional convex hull per config in the embedded space."
                ], className="small"),
            ], className="mb-0"),
        ], className="border rounded p-3 bg-white mb-3 small text-muted"),
        html.Div(id="topography-plot-container", className="mb-4"),
        html.Div([
            html.Label("Cases per configuration", className="fw-bold small d-block mb-1"),
            dcc.Dropdown(
                id="topography-n-cases",
                options=[{"label": str(n), "value": n} for n in [3, 5, 10, 15, 20, 25, 50]],
                value=5,
                clearable=False,
                style={"minWidth": "120px"},
            ),
            html.Label("Columns to show in best-fitting table", className="fw-bold small d-block mb-1 mt-2"),
            dcc.Dropdown(
                id="topography-table-columns",
                multi=True,
                options=[],
                value=[],
                placeholder="Select columns from base data or label file...",
                style={"minWidth": "280px"},
            ),
        ], className="mb-2"),
        html.Div(id="topography-best-cases", className="mb-4"),
        html.Div([
            html.H5("Export topography data", className="mb-2"),
            html.P("Select data columns and topography results to include in a CSV download. Export is for the entire data: one file with all categorical years (panel of configuration and year), or the single dataset for cross-sectional runs. Every export includes configuration and nearest_configuration (exact solution term, e.g. A*~B*C) and year (categorical); year is blank for cross-sectional.", className="text-muted small mb-2"),
            dbc.Row([
                dbc.Col([
                    html.Label("Data columns to include", className="fw-bold small d-block mb-1"),
                    dcc.Dropdown(
                        id="topography-export-data-columns",
                        multi=True,
                        options=[],
                        value=[],
                        placeholder="Select dataset columns...",
                        style={"minWidth": "260px"},
                    ),
                ], width=12, md=6),
                dbc.Col([
                    html.Label("Topography results to include", className="fw-bold small d-block mb-1"),
                    dcc.Checklist(
                        id="topography-export-results",
                        options=[
                            {"label": " Closeness to each config (current method)", "value": "closeness_configs"},
                            {"label": " Nearest configuration (exact term), closeness to nearest/2nd, margin", "value": "nearest_margin"},
                            {"label": " Cases 2D (PC1, PC2)", "value": "cases_2d"},
                            {"label": " Top-3 configs and closenesses", "value": "top3"},
                            {"label": " All proximity methods (closeness per method per config)", "value": "all_methods"},
                        ],
                        value=["closeness_configs", "nearest_margin"],
                        className="mb-0",
                    ),
                ], width=12, md=6),
            ], className="g-3 mb-2"),
            dbc.Row([
                dbc.Col([
                    dbc.Button("Download CSV", id="topography-export-btn", color="primary", outline=True, size="sm", className="mt-1"),
                ], width="auto"),
                dbc.Col([
                    dbc.Button("Save page as HTML (zip)", id="topography-save-html-btn", color="secondary", outline=True, size="sm", className="mt-1"),
                    html.Span(" Shareable package: open index.html in a browser; includes plot, tables, and data CSV. No server needed.", className="text-muted small ms-2"),
                ], width="auto"),
            ], className="g-2 mt-1 align-items-center"),
            dcc.Download(id="topography-export-download"),
            dcc.Download(id="topography-save-html-download"),
        ], className="border rounded p-3 bg-white mb-4"),
        html.Div(id="topography-method-definitions", className="mt-5 border rounded p-4 bg-light"),
    ], className="container mt-4")


def _topography_closeness_export_text(method: str, center_mode: str) -> str:
    """Short plain-text description of how closeness is computed, for export (HTML and CSV)."""
    method = method or "fuzzy_min"
    center_mode = center_mode or "empirical"
    method_labels = {
        "weighted_euclidean": "Weighted Euclidean (distance-based: closeness = 1/(1+D))",
        "fuzzy_min": "Fuzzy membership (min t-norm)",
        "fuzzy_product": "Fuzzy membership (product t-norm)",
        "cosine": "Cosine similarity",
    }
    method_label = method_labels.get(method, method)
    if center_mode == "ideal":
        return (
            f"Closeness in this export: measured from the ideal configurational center (1/0 target per condition) "
            f"using {method_label}."
        )
    return (
        f"Closeness in this export: measured in the 2D embedding as 1/(1+d) to the empirical center of each configuration. "
        f"Proximity method used for embedding and assignment: {method_label}. "
        "Empirical centers are weighted averages of cases that match each configuration (closeness ≥ τ)."
    )


def _topography_definitions_content(method: str, center_mode: str = "empirical"):
    """Build 'Definitions (How to read this plot)' section. Updates when proximity method or center mode changes."""
    method = method or "weighted_euclidean"
    center_mode = center_mode or "empirical"
    blocks = [
        html.H4("Definitions (How to read this plot)", className="mb-3"),
        html.P("This plot places each case in a 2-dimensional map built from ALL predictors (the original data can have many predictors; we compress them into 2D for visualization). Points that are close together on the plot have similar predictor profiles overall. Configuration markers show where cases that strongly match a configuration tend to cluster in the data.", className="mb-2"),
        html.P([html.Strong("The axes "), "are not single predictors. They are the two main directions of variation found across all predictors after dimensionality reduction (e.g., PCA). Use the plot to compare relative positions, not to interpret an axis as 'AI' or 'bureaucracy'."], className="mb-2"),
    ]
    if center_mode == "ideal":
        blocks.append(html.P([html.Strong("Configuration centers "), "are set to the IDEAL type for each configuration: for each condition in the term, 1 if present and 0 if absent (eliminated conditions can be 0.5). The center is the solution target, not an average of cases."], className="mb-2"))
    else:
        blocks.append(html.P([html.Strong("Configuration centers "), "are EMPIRICAL centers: the weighted average of the cases that match the configuration strongly (closeness ≥ τ). They are data-driven, not perfect 0/1 ideal types."], className="mb-2"))
        blocks.append(html.P([html.Strong("For reference (empirical center formula): "), "For configuration j, with case vectors X_i and scores S_ij: Center_j = (Σ_i w_ij · X_i) / (Σ_i w_ij), where w_ij = S_ij for cases with S_ij ≥ τ (threshold)."], className="mb-2 small text-muted"))
        blocks.append(html.P([html.Strong("We use a threshold τ "), "(default 0.5) so that only cases that meaningfully match a configuration influence where its center is placed. If we included weak matches, all centers would drift toward the middle and become less informative."], className="mb-2"))
    blocks.append(html.P([html.Strong("For each case, the nearest configuration "), "is simply the one with the highest score S_ij among all configurations. This is used for coloring or labeling."], className="mb-3"))
    # Approach-specific block
    if method == "weighted_euclidean":
        blocks.append(html.H6("Chosen approach: Weighted Euclidean", className="mt-3 mb-2"))
        blocks.append(html.P("This method treats each configuration as a reference pattern (present=1, absent=0), but it computes distance using only the conditions that the configuration actually specifies. A case is close if its calibrated values are near the specified pattern on those conditions."))
        blocks.append(html.P([html.Strong("Formula (for reference): "), "D(i,j) = sqrt( Σ_l w_jl (m_il − t_jl)² / Σ_l w_jl ); Closeness S_ij = 1 / (1 + D(i,j)); where m_il is case membership in condition l, t_jl is 1 if present and 0 if absent, and w_jl=1 only for conditions used in that configuration."], className="small text-muted"))
    elif method == "fuzzy_min":
        blocks.append(html.H6("Chosen approach: Fuzzy membership (min t-norm)", className="mt-3 mb-2"))
        blocks.append(html.P("This method stays closest to fsQCA logic: a configuration is an 'AND' of its conditions. A case's membership in the configuration is limited by its weakest matching condition (the smallest value)."))
        blocks.append(html.P([html.Strong("Formula (for reference): "), "For each active condition l: u_ijl = m_il if the condition is present, or (1−m_il) if absent. Membership S_ij = min over active l of u_ijl."], className="small text-muted"))
    elif method == "fuzzy_product":
        blocks.append(html.H6("Chosen approach: Fuzzy membership (product t-norm)", className="mt-3 mb-2"))
        blocks.append(html.P("This is similar to the min method, but stricter. It multiplies matching across conditions. If a case is weak on even one condition, the product drops quickly. This often creates stronger separation between strong and weak matches."))
        blocks.append(html.P([html.Strong("Formula (for reference): "), "u_ijl defined as above. Membership S_ij = Π over active l of u_ijl."], className="small text-muted"))
        blocks.append(html.P("Because multiplication shrinks quickly when there are many conditions, values can become small. That is normal; it means strong membership requires being fairly high on all conditions.", className="small text-warning"))
    else:
        blocks.append(html.H6("Chosen approach: Cosine similarity", className="mt-3 mb-2"))
        blocks.append(html.P("This method compares the overall pattern of a case to a configuration, focusing on whether the case points in a similar direction (pattern), rather than matching exact levels. It can be useful when many predictors sit near the middle (around 0.5)."))
        blocks.append(html.P([html.Strong("Formula (for reference): "), "cos(i,j) = (x_i · c_j) / (||x_i|| · ||c_j||); Closeness S_ij = (cos(i,j) + 1)/2; computed only over the conditions specified in the configuration."], className="small text-muted"))
    # Configuration centers definition (both options)
    blocks.append(html.H6("Configuration centers", className="mt-3 mb-2"))
    blocks.append(html.P([html.Strong("Empirical (center of matching cases): "), "The center is the weighted average of case profiles (in predictor space) for cases that match the configuration (e.g. closeness ≥ τ). It is data-driven: where cases that fit this configuration actually sit."], className="mb-1"))
    blocks.append(html.P([html.Strong("Ideal (1/0 target per condition): "), "The center is the theoretical ideal type for the configuration—for each condition in the term, 1 if present and 0 if absent (eliminated conditions can be 0.5). It is the solution target, not an average of cases."], className="mb-0"))
    return html.Div(blocks, className="mb-0")


def _load_topography_dataset_columns(run_id: Optional[str]) -> Tuple[Optional[List[str]], Optional[str]]:
    """Load dataset path from run spec and return (list of column names, error message)."""
    if not run_id:
        return None, None
    run_dir = _resolve_run_dir(run_id)
    if run_dir is None:
        return None, "Run directory not found."
    spec_path = run_dir / "spec.json"
    if not spec_path.exists():
        return None, "Run directory has no spec.json."
    try:
        with open(spec_path, "r") as f:
            spec = json.load(f)
    except Exception as e:
        return None, str(e)
    dataset_path = spec.get("dataset")
    if not dataset_path:
        return None, "No dataset path in spec."
    if not Path(dataset_path).is_absolute():
        dataset_path = PROJECT_ROOT / dataset_path
    if not Path(dataset_path).exists():
        return None, "Dataset file not found."
    try:
        df = pd.read_csv(dataset_path, nrows=0)
        return list(df.columns), None
    except Exception as e:
        return None, str(e)


def _load_topography_categorical(run_id: Optional[str]) -> Optional[dict]:
    """If run_id is a categorical parent (summary JSON present), return {years: [...], per_year: {label: {run_dir, dataset_path, columns}}}."""
    if not run_id:
        return None
    parent_dir = _resolve_run_dir(run_id)
    if parent_dir is None:
        return None
    sum_path = _categorical_summary_path(parent_dir)
    if not sum_path:
        return None
    try:
        with open(sum_path, "r") as f:
            long_sum = json.load(f)
    except Exception:
        return None
    years_list = long_sum.get("years") or []
    if not years_list:
        return None
    def _year_sort_key(y):
        v = y.get("year", "?")
        if isinstance(v, (int, float)):
            return (0, float(v))
        s = str(v).strip()
        if s.replace("-", "").isdigit():
            return (0, float(s))
        return (1, 0)
    years_list = sorted(years_list, key=_year_sort_key)
    per_year = {}
    for y in years_list:
        year = y.get("year", "?")
        year_key = str(year)
        subdir = _resolve_run_dir(y.get("run_dir", ""))
        if subdir is None or not subdir.exists():
            continue
        spec_path = subdir / "spec.json"
        if not spec_path.exists():
            continue
        try:
            with open(spec_path, "r") as f:
                spec = json.load(f)
        except Exception:
            continue
        dataset_path = spec.get("dataset")
        if not dataset_path:
            continue
        if not Path(dataset_path).is_absolute():
            dataset_path = PROJECT_ROOT / dataset_path
        if not Path(dataset_path).exists():
            continue
        try:
            df = pd.read_csv(dataset_path, nrows=0)
            cols = list(df.columns)
        except Exception:
            continue
        per_year[year_key] = {"run_dir": str(subdir), "dataset_path": str(dataset_path), "columns": cols}
    if not per_year:
        return None
    years_ordered = [str(y.get("year", "?")) for y in years_list if str(y.get("year", "?")) in per_year]
    return {"years": years_ordered, "per_year": per_year}


@app.callback(
    [Output("topography-setup-content", "children"), Output("topography-setup-label-dropdown", "children"), Output("topography-settings", "data", allow_duplicate=True)],
    [Input("url", "pathname"), Input("current-run-id", "data")],
    [State("topography-settings", "data")],
    prevent_initial_call=True,
)
def topography_setup_content(pathname, run_id, settings):
    """On /topography, show description and case label dropdown(s). For categorical: one label column per year (can differ by year)."""
    if pathname != "/topography":
        return dash.no_update, dash.no_update, dash.no_update
    settings = dict(settings or {})
    # Categorical run: per-year label dropdowns
    long_data = _load_topography_categorical(run_id)
    if long_data:
        years = long_data["years"]
        per_year = long_data["per_year"]
        settings["categorical"] = True
        if "label_col_by_year" not in settings or not settings["label_col_by_year"]:
            settings["label_col_by_year"] = {y: "" for y in years}
        content = html.P("For categorical analysis, each slice's file can have different column names. Select the case label column for each slice (e.g. country name, ID). You can optionally upload a detail file per slice; then choose which columns to match and which to show on hover.", className="text-muted mb-2")
        dropdowns = []
        for year in years:
            info = per_year.get(year, {})
            cols = info.get("columns") or []
            opts = [{"label": "No label (use row index)", "value": ""}] + [{"label": c, "value": c} for c in cols]
            dropdowns.append(html.Div([
                html.Div([
                    html.Label(f"Year {year}: label column", className="fw-bold small"),
                    dcc.Dropdown(
                        id={"type": "topography-label-year", "index": year},
                        options=opts,
                        value=settings.get("label_col_by_year", {}).get(year, "") or "",
                        placeholder="Optional",
                        clearable=True,
                        style={"maxWidth": "320px"},
                    ),
                ], className="mb-2"),
                html.Div([
                    html.Span("Optional: detail file for this year — ", className="text-muted small"),
                    dcc.Upload(
                        id={"type": "topography-details-upload", "index": year},
                        children=html.Div(["Upload CSV"], className="small"),
                        style={"border": "1px dashed #ccc", "padding": "0.35rem 0.75rem", "display": "inline-block", "cursor": "pointer", "borderRadius": "4px"},
                    ),
                    html.Div(id={"type": "topography-details-match-section", "index": year}, className="mt-2"),
                    dbc.Button("Clear details file", id={"type": "topography-details-clear", "index": year}, color="secondary", size="sm", className="mt-1"),
                ], className="border-left pl-3 mb-3"),
            ], className="mb-3"))
        return content, html.Div(dropdowns), settings
    # Cross-sectional: single label dropdown
    settings["categorical"] = False
    cols, err = _load_topography_dataset_columns(run_id)
    if err or cols is None:
        msg = err or "Load results from the Results page first, then open Topography."
        return html.P(msg, className="text-warning"), html.Div(), dash.no_update
    options = [{"label": "No label (use row index)", "value": ""}] + [{"label": c, "value": c} for c in cols]
    dropdown = dcc.Dropdown(
        id="topography-label-col",
        options=options,
        value="",
        placeholder="Optional: column to show on hover",
        clearable=True,
        style={"maxWidth": "320px"},
    )
    content = html.P("Does your dataset contain a label for each case (e.g. country name, ID) to show when hovering over points? Select it below. You can optionally upload a detail file and choose which columns to match and show on hover.")
    return content, html.Div([
        html.Label("Case label column", className="fw-bold small"),
        dropdown,
        html.Div([
            html.Span("Optional: detail file — ", className="text-muted small"),
            dcc.Upload(
                id={"type": "topography-details-upload", "index": "_"},
                children=html.Div(["Upload CSV"], className="small"),
                style={"border": "1px dashed #ccc", "padding": "0.35rem 0.75rem", "display": "inline-block", "cursor": "pointer", "borderRadius": "4px"},
            ),
            html.Div(id={"type": "topography-details-match-section", "index": "_"}, className="mt-2"),
            dbc.Button("Clear details file", id={"type": "topography-details-clear", "index": "_"}, color="secondary", size="sm", className="mt-1"),
        ], className="mt-2"),
    ], className="mb-3"), dash.no_update


@app.callback(
    Output("topography-settings", "data", allow_duplicate=True),
    Input({"type": "topography-label-year", "index": ALL}, "value"),
    [State({"type": "topography-label-year", "index": ALL}, "id"), State("topography-settings", "data")],
    prevent_initial_call=True,
)
def topography_store_label_by_year(values, ids, settings):
    """Persist per-year label column choices for categorical topography."""
    if not ids or not values:
        return dash.no_update
    settings = dict(settings or {})
    settings["label_col_by_year"] = {str(i["index"]): (v or "") for i, v in zip(ids, values)}
    return settings


@app.callback(
    Output("topography-settings", "data", allow_duplicate=True),
    Input("topography-label-col", "value"),
    State("topography-settings", "data"),
    prevent_initial_call=True,
)
def topography_store_label(label_col, settings):
    """Persist selected case label column for use on plot page."""
    if settings is None:
        settings = {"method": "weighted_euclidean", "label_col": None}
    settings = dict(settings)
    settings["label_col"] = label_col if label_col else None
    return settings


@app.callback(
    Output("topography-details-by-year", "data", allow_duplicate=True),
    [
        Input({"type": "topography-details-upload", "index": ALL}, "contents"),
        Input({"type": "topography-details-clear", "index": ALL}, "n_clicks"),
    ],
    [State("topography-details-by-year", "data"), State({"type": "topography-details-upload", "index": ALL}, "id"), State("topography-settings", "data")],
    prevent_initial_call=True,
)
def topography_parse_details_upload_by_year(contents_list, n_clicks_list, details_by_year, upload_ids, settings):
    """Parse uploaded CSV for a given year (or '_') and store in topography-details-by-year. Use ALL so Output can be fixed store."""
    details_by_year = dict(details_by_year or {})
    upload_ids = upload_ids or []
    contents_list = contents_list or []
    trigger = callback_context.triggered_id

    # Clear button: use trigger to get key; remove from cache and store
    if trigger and isinstance(trigger, dict) and trigger.get("type") == "topography-details-clear":
        key = str(trigger.get("index", ""))
        entry = details_by_year.get(key)
        if entry and entry.get("upload_id"):
            TOPOGRAPHY_DETAILS_CACHE.pop(entry["upload_id"], None)
        details_by_year.pop(key, None)
        return details_by_year

    # Upload: use trigger to know which year/slot fired, then take that slot's contents (so year 2+ work)
    if not trigger or not isinstance(trigger, dict) or trigger.get("type") != "topography-details-upload":
        return dash.no_update
    key = str(trigger.get("index", ""))
    idx = next((i for i, uid in enumerate(upload_ids) if str((uid or {}).get("index")) == key), None)
    if idx is None or idx >= len(contents_list):
        return dash.no_update
    contents = contents_list[idx]
    if not contents:
        return dash.no_update
    try:
        _, payload = contents.split(",", 1)
        decoded = base64.b64decode(payload)
        df = pd.read_csv(io.BytesIO(decoded))
        cols = list(df.columns)
        # Store full data in server-side cache so we don't send huge payload in Store (avoids callback timeout)
        upload_id = str(uuid.uuid4())
        TOPOGRAPHY_DETAILS_CACHE[upload_id] = {"data": df.to_dict("records"), "columns": cols}
        # Apply saved preferences (match/hover column names) if any.
        # match_col_original = column in base/original data; match_col_details = column in this details file.
        prefs = (settings or {}).get("details_prefs") or {}
        key_prefs = prefs.get(key) or {}
        details_by_year[key] = {
            "upload_id": upload_id,
            "columns": cols,
            "match_col_original": key_prefs.get("match_col_original"),  # base dataset column – not in cols (cols = details)
            "match_col_details": key_prefs.get("match_col_details") if key_prefs.get("match_col_details") in cols else None,
            "hover_columns": [c for c in (key_prefs.get("hover_columns") or []) if c in cols],
        }
        return details_by_year
    except Exception:
        return dash.no_update


@app.callback(
    Output({"type": "topography-details-match-section", "index": ALL}, "children"),
    [Input("topography-details-by-year", "data"), Input("current-run-id", "data")],
    [State({"type": "topography-details-match-section", "index": ALL}, "id")],
)
def topography_build_match_sections_by_year(details_by_year, run_id, match_section_ids):
    """For each year (or '_') with uploaded details, show match columns + hover columns selection."""
    details_by_year = details_by_year or {}
    if not run_id or not match_section_ids:
        return [html.Div()] * len(match_section_ids)
    long_data = _load_topography_categorical(run_id)
    out = []
    for sid in match_section_ids:
        key = str(sid.get("index", ""))
        entry = details_by_year.get(key)
        if not entry:
            out.append(html.Div())
            continue
        cols_details = entry.get("columns") or []
        if not cols_details:
            out.append(html.Div())
            continue
        if long_data:
            per_year = long_data.get("per_year") or {}
            info = per_year.get(key, {}) if key != "_" else None
            cols_original = (info or {}).get("columns") or []
        else:
            cols_original = (_load_topography_dataset_columns(run_id)[0] or []) if key == "_" else []
        if not cols_original:
            out.append(html.P("Original columns not available for this year.", className="text-muted small"))
            continue
        match_orig = entry.get("match_col_original") or ""
        match_details = entry.get("match_col_details") or ""
        hover_cols = entry.get("hover_columns") or []
        opts_orig = [{"label": c, "value": c} for c in cols_original]
        opts_details = [{"label": c, "value": c} for c in cols_details]
        children = [
            html.Label("Column in original data to match", className="fw-bold small d-block mt-2"),
            dcc.Dropdown(
                id={"type": "topography-details-match-col-original", "index": key},
                options=opts_orig,
                value=match_orig if match_orig in cols_original else None,
                placeholder="Select column (e.g. country, ID)",
                clearable=True,
                style={"maxWidth": "320px"},
            ),
            html.Label("Column in details file to match", className="fw-bold small d-block mt-2"),
            dcc.Dropdown(
                id={"type": "topography-details-match-col-details", "index": key},
                options=opts_details,
                value=match_details if match_details in cols_details else None,
                placeholder="Select column",
                clearable=True,
                style={"maxWidth": "320px"},
            ),
            html.Label("Columns from details file to show on hover", className="fw-bold small d-block mt-3"),
            dcc.Checklist(
                id={"type": "topography-details-hover-columns", "index": key},
                options=[{"label": c, "value": c} for c in cols_details],
                value=[c for c in hover_cols if c in cols_details],
                className="mb-0",
            ),
        ]
        out.append(html.Div(children, className="border rounded p-3 bg-light"))
    return out


@app.callback(
    Output("topography-details-by-year", "data", allow_duplicate=True),
    [
        Input({"type": "topography-details-match-col-original", "index": ALL}, "value"),
        Input({"type": "topography-details-match-col-details", "index": ALL}, "value"),
        Input({"type": "topography-details-hover-columns", "index": ALL}, "value"),
    ],
    [State("topography-details-by-year", "data"), State({"type": "topography-details-match-col-original", "index": ALL}, "id")],
    prevent_initial_call=True,
)
def topography_store_details_settings_by_year(match_orig_list, match_details_list, hover_cols_list, details_by_year, ids):
    """Persist match and hover column choices per year/key in topography-details-by-year (no MATCH so Output is fixed store)."""
    if not ids:
        return dash.no_update
    details_by_year = dict(details_by_year or {})
    for i, comp_id in enumerate(ids):
        key = str((comp_id or {}).get("index", ""))
        if key not in details_by_year:
            continue
        match_orig = match_orig_list[i] if i < len(match_orig_list) else None
        match_details = match_details_list[i] if i < len(match_details_list) else None
        hover_cols = hover_cols_list[i] if i < len(hover_cols_list) else None
        details_by_year[key] = {**details_by_year[key], "match_col_original": match_orig, "match_col_details": match_details, "hover_columns": list(hover_cols or [])}
    return details_by_year


@app.callback(
    Output("topography-prefs-dirty", "data"),
    [Input("topography-settings", "data"), Input("topography-details-by-year", "data")],
    [State("current-run-id", "data")],
)
def topography_persist_prefs(settings, details_by_year, run_id):
    """When topography settings or details-by-year change and a run is loaded, save preferences to run directory (names only)."""
    if not run_id:
        return dash.no_update
    _save_topography_prefs(run_id, settings, details_by_year)
    return datetime.now().isoformat()


@app.callback(
    [
        Output("topography-categorical-wrapper", "style"),
        Output("topography-year-slider", "max"),
        Output("topography-year-slider", "marks"),
        Output("topography-year-slider", "value"),
    ],
    [Input("url", "pathname"), Input("current-run-id", "data")],
)
def topography_categorical_controls(pathname, run_id):
    """Show categorical view mode and year slider when current run is categorical; set slider range from years."""
    hide = {"display": "none"}
    if pathname != "/topography/plot" or not run_id:
        return hide, 1, {0: "—"}, 0
    long_data = _load_topography_categorical(run_id)
    if not long_data:
        return hide, 1, {0: "—"}, 0
    years = long_data["years"]
    n = len(years)
    if n == 0:
        return hide, 1, {0: "—"}, 0
    marks = {i: str(years[i]) for i in range(n)}
    return {"display": "block"}, max(0, n - 1), marks, 0


@app.callback(
    [
        Output("recent-operations-block", "style"),
        Output("recent-operations-container", "children"),
        Output("recent-operations-list", "data"),
    ],
    [Input("url", "pathname")],
    [State("analysis-mode", "data")],
)
def fill_recent_operations(pathname, mode):
    """Show recent-operations block only on Data page. Content: dropdown of recent ops + Open button."""
    if pathname != "/data" or mode not in ("cross_sectional", "categorical"):
        return {"display": "none"}, dash.no_update, dash.no_update
    ops = load_recent_operations(mode)
    if not ops:
        content = html.Div([
            html.P("No recent operations for this analysis type. Complete a run from data → results to see them here.", className="small text-muted mb-0"),
            dcc.Dropdown(id="recent-ops-dropdown", options=[], placeholder="No recent operations", disabled=True),
            dbc.Button("Open results", id="btn-open-recent", color="outline-primary", size="sm", className="mt-2", disabled=True),
        ])
    else:
        options = []
        for o in ops:
            ts = (o.get("timestamp") or "")[:16].replace("T", " ")
            label = f"{o.get('dataset_name') or 'Run'} | {o.get('outcome') or '?'} | {ts}"
            options.append({"label": label, "value": o.get("run_id")})
        content = html.Div([
            dcc.Dropdown(id="recent-ops-dropdown", options=options, placeholder="Select a recent operation", clearable=True),
            dbc.Button("Open results", id="btn-open-recent", color="outline-primary", size="sm", className="mt-2"),
        ])
    return {"display": "block"}, content, ops


def _spec_and_uploaded_files_from_run(run_id: str):
    """Load data and parameters from a run directory (no results). Returns (model_spec, uploaded_files) or (None, None).
    For cross-section: run_id is the run dir with spec.json. For categorical: run_id is parent dir with categorical (or legacy) summary JSON."""
    if not run_id:
        return None, None
    run_path = _resolve_run_dir(run_id)
    if run_path is None or not run_path.exists():
        return None, None
    sum_path = _categorical_summary_path(run_path)
    if sum_path:
        try:
            with open(sum_path, "r", encoding="utf-8") as f:
                long_sum = json.load(f)
        except Exception:
            return None, None
        years_list = long_sum.get("years") or []
        if not years_list:
            return None, None
        # Build spec from first year; build uploaded_files from all years
        first_subdir = Path(years_list[0].get("run_dir", ""))
        if not first_subdir.exists():
            first_subdir = run_path / str(years_list[0].get("year", ""))
        if not first_subdir.exists():
            return None, None
        spec_path = first_subdir / "spec.json"
        if not spec_path.exists():
            return None, None
        with open(spec_path, "r", encoding="utf-8") as f:
            spec = json.load(f)
        categorical_datasets = []
        uploaded_files = []
        for y in years_list:
            subdir = Path(y.get("run_dir", ""))
            if not subdir.exists():
                subdir = run_path / str(y.get("year", ""))
            yr = y.get("year", "?")
            if subdir.exists():
                sp = subdir / "spec.json"
                if sp.exists():
                    try:
                        with open(sp, "r", encoding="utf-8") as f:
                            ys = json.load(f)
                        ds = ys.get("dataset", "")
                        categorical_datasets.append({"year": yr, "path": ds, "filename": Path(ds).name if ds else ""})
                        uploaded_files.append({"path": ds, "filename": Path(ds).name if ds else "", "year": yr})
                    except Exception:
                        pass
        spec["categorical_datasets"] = categorical_datasets
        _an = long_sum.get("categorical_analysis_name") or long_sum.get("longitudinal_analysis_name")
        if _an:
            spec["categorical_analysis_name"] = _an
        return spec, uploaded_files
    # Cross-sectional: single spec.json in run_dir
    spec_path = run_path / "spec.json"
    if not spec_path.exists():
        return None, None
    try:
        with open(spec_path, "r", encoding="utf-8") as f:
            spec = json.load(f)
    except Exception:
        return None, None
    ds = spec.get("dataset", "")
    uploaded_files = [{"path": ds, "filename": Path(ds).name if ds else ""}]
    return spec, uploaded_files


@app.callback(
    [
        Output("model-spec", "data", allow_duplicate=True),
        Output("uploaded-files", "data", allow_duplicate=True),
        Output("cross-sectional-files", "data", allow_duplicate=True),
        Output("url", "pathname", allow_duplicate=True),
        Output("topography-settings", "data", allow_duplicate=True),
    ],
    [Input("btn-open-recent", "n_clicks")],
    [State("recent-ops-dropdown", "value"), State("topography-settings", "data")],
    prevent_initial_call=True,
)
def open_recent_operation(n_clicks, run_id, current_settings):
    """Resume a recent operation: load data/parameters (spec + uploaded files) and topography preferences."""
    if not n_clicks or not run_id:
        return dash.no_update, dash.no_update, dash.no_update, dash.no_update, dash.no_update
    spec, uploaded_files = _spec_and_uploaded_files_from_run(run_id)
    if spec is None or uploaded_files is None:
        return dash.no_update, dash.no_update, dash.no_update, dash.no_update, dash.no_update
    settings = dict(current_settings or {})
    prefs = _load_topography_prefs(run_id)
    if prefs:
        if prefs.get("label_col") is not None:
            settings["label_col"] = prefs["label_col"]
        if prefs.get("label_col_by_year") is not None:
            settings["label_col_by_year"] = prefs.get("label_col_by_year") or {}
        if prefs.get("details_prefs") is not None:
            settings["details_prefs"] = prefs["details_prefs"]
    # For cross-sectional resume (single file, no categorical), set cross-sectional-files
    long_ds = _spec_categorical_datasets(spec)
    cross_files = uploaded_files if len(uploaded_files) == 1 and len(long_ds) < 2 else None
    return spec, uploaded_files, cross_files, "/data", settings


# Marker symbols for all-years plot (one per year)
_TOPOGRAPHY_YEAR_SYMBOLS = ["circle", "square", "diamond", "cross", "x", "triangle-up", "triangle-down", "hexagon"]
TOPOGRAPHY_PREFS_FILENAME = "topography_prefs.json"


def _load_topography_prefs(run_id):
    """Load saved topography preferences (label col, details match/hover names) from run directory. No file data."""
    if not run_id:
        return None
    path = Path(run_id) / TOPOGRAPHY_PREFS_FILENAME
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _save_topography_prefs(run_id, settings, details_by_year):
    """Save topography preferences to run directory (names/parameters only, no uploaded file data)."""
    if not run_id:
        return
    run_path = Path(run_id)
    if not run_path.is_dir():
        return
    settings = settings or {}
    details_by_year = details_by_year or {}
    # Start from any existing details_prefs in settings (e.g. from resume) so we don't drop them when details_by_year is empty
    details_prefs = dict(settings.get("details_prefs") or {})
    for k, v in details_by_year.items():
        if isinstance(v, dict):
            details_prefs[k] = {
                "match_col_original": v.get("match_col_original"),
                "match_col_details": v.get("match_col_details"),
                "hover_columns": list(v.get("hover_columns") or []),
            }
    prefs = {
        "label_col": settings.get("label_col"),
        "label_col_by_year": settings.get("label_col_by_year") or {},
        "details_prefs": details_prefs,
    }
    try:
        with open(run_path / TOPOGRAPHY_PREFS_FILENAME, "w", encoding="utf-8") as f:
            json.dump(prefs, f, indent=2)
    except Exception:
        pass


def _resolve_details_data(entry):
    """Return {data, columns} for hover from entry (uses TOPOGRAPHY_DETAILS_CACHE when entry has upload_id)."""
    if not entry:
        return None
    upload_id = entry.get("upload_id")
    if upload_id and upload_id in TOPOGRAPHY_DETAILS_CACHE:
        return TOPOGRAPHY_DETAILS_CACHE[upload_id]
    if entry.get("data") is not None and entry.get("columns") is not None:
        return {"data": entry["data"], "columns": entry["columns"]}
    return None


def _details_hover_suffixes(df, details_data, match_orig, match_details, hover_columns):
    """Merge df with details on match columns; return list of hover HTML snippets (one per row of df)."""
    if not details_data or not match_orig or not match_details or not hover_columns:
        return [""] * len(df)
    data = details_data.get("data") or []
    cols = details_data.get("columns") or []
    if not data or not cols:
        return [""] * len(df)
    details_df = pd.DataFrame(data)
    if match_orig not in df.columns or match_details not in details_df.columns:
        return [""] * len(df)
    hover_cols = [c for c in hover_columns if c in details_df.columns]
    if not hover_cols:
        return [""] * len(df)
    # Normalize key columns to string so e.g. "15-1099.02" matches across base and details
    left_key = df[match_orig].astype(str).str.strip()
    details_df = details_df.drop_duplicates(subset=[match_details], keep="first").copy()
    details_df[match_details] = details_df[match_details].astype(str).str.strip()
    merged = left_key.to_frame(name=match_orig).merge(
        details_df, left_on=match_orig, right_on=match_details, how="left", suffixes=("", "_detail")
    )
    result = []
    for i in range(len(df)):
        row = merged.iloc[i]
        parts = [f"{c}: {row[c]}" for c in hover_cols]
        result.append("<br>".join(str(p) for p in parts) if parts else "")
    return result


def _details_row_values(df, details_data, match_orig, match_details, hover_columns):
    """Merge df with details on match columns; return list of dicts (one per row of df) with keys = hover_columns."""
    if not details_data or not match_orig or not match_details or not hover_columns:
        return [{}] * len(df)
    data = details_data.get("data") or []
    cols = details_data.get("columns") or []
    if not data or not cols:
        return [{}] * len(df)
    details_df = pd.DataFrame(data)
    if match_orig not in df.columns or match_details not in details_df.columns:
        return [{}] * len(df)
    hover_cols = [c for c in hover_columns if c in details_df.columns]
    if not hover_cols:
        return [{}] * len(df)
    # Normalize key columns to string so codes match; one row per key in details to keep 1:1 with base
    left_key = df[match_orig].astype(str).str.strip()
    details_df = details_df.drop_duplicates(subset=[match_details], keep="first").copy()
    details_df[match_details] = details_df[match_details].astype(str).str.strip()
    merged = left_key.to_frame(name=match_orig).merge(
        details_df, left_on=match_orig, right_on=match_details, how="left", suffixes=("", "_detail")
    )
    result = []
    for i in range(len(df)):
        row = merged.iloc[i]
        result.append({c: row[c] for c in hover_cols})
    return result


def _topography_plot_all_years(
    long_data, method, threshold, color_mode, settings, details_by_year=None,
    dim_mode="2d", closeness_encoding="opacity", show_voronoi=None, voronoi_style="boundaries",
    show_hulls=None, show_margin=None,
):
    """Build one topography plot with all years: color = nearest config (discrete), shape = year; optional Voronoi/hulls/margin."""
    if not HAS_PLOTLY or not HAS_TOPGRAPHY:
        return html.Div(), html.P("Missing plotly or topography.", className="text-warning")
    years = long_data["years"]
    per_year = long_data["per_year"]
    method = method or "weighted_euclidean"
    threshold = threshold if threshold is not None else 0.5
    label_col_by_year = (settings or {}).get("label_col_by_year") or {}
    # Collect union of parsimonious terms and common conditions from first year
    all_terms_set = set()
    conditions = None
    year_run_dirs = {}
    for year in years:
        info = per_year.get(year, {})
        run_dir = Path(info.get("run_dir", ""))
        if not run_dir.exists():
            continue
        year_run_dirs[year] = run_dir
        sol_path = run_dir / "solutions.json"
        spec_path = run_dir / "spec.json"
        if not sol_path.exists() or not spec_path.exists():
            continue
        try:
            with open(spec_path, "r") as f:
                spec = json.load(f)
            with open(sol_path, "r") as f:
                sol = json.load(f)
        except Exception:
            continue
        if conditions is None:
            conditions = spec.get("conditions") or sol.get("conditions") or []
        par = sol.get("parsimonious") or {}
        for t in par.get("terms") or []:
            term_str = t.get("term", "")
            if term_str:
                all_terms_set.add(term_str)
    if not conditions or not all_terms_set:
        return html.Div(), html.P("No conditions or parsimonious terms across years.", className="text-warning")
    global_terms = sorted(all_terms_set)
    global_configs = parse_config_terms(global_terms, conditions)
    if not global_configs:
        return html.Div(), html.P("Could not parse configuration terms.", className="text-warning")
    # Stack closeness and M (predictor space) for empirical centers + PCA
    details_by_year = details_by_year or {}
    closeness_list = []
    M_list = []
    year_per_row = []
    labels_per_row = []
    details_per_row = []
    for year in years:
        info = per_year.get(year, {})
        run_dir = year_run_dirs.get(year)
        if not run_dir:
            continue
        dataset_path = info.get("dataset_path")
        if not dataset_path or not Path(dataset_path).exists():
            continue
        try:
            df = pd.read_csv(dataset_path)
        except Exception:
            continue
        missing = [c for c in conditions if c not in df.columns]
        if missing:
            continue
        M = df[conditions].values
        try:
            from topography import safe_matrix
            M = safe_matrix(M)
        except Exception:
            M = np.asarray(M, dtype=np.float64)
        cl = proximity_matrix(M, global_configs, conditions, method)
        closeness_list.append(cl)
        M_list.append(M)
        n_r = cl.shape[0]
        year_per_row.extend([year] * n_r)
        label_col = label_col_by_year.get(year, "")
        if label_col and label_col in df.columns:
            labels_per_row.extend(df[label_col].astype(str).tolist())
        else:
            labels_per_row.extend([f"{year} case {i+1}" for i in range(n_r)])
        entry = details_by_year.get(str(year))
        details_data = _resolve_details_data(entry) if entry else None
        if entry and details_data:
            details_per_row.extend(_details_hover_suffixes(
                df, details_data, entry.get("match_col_original"), entry.get("match_col_details"), entry.get("hover_columns") or [],
            ))
        else:
            details_per_row.extend([""] * n_r)
    if not closeness_list:
        return html.Div(), html.P("No valid year data.", className="text-warning")
    closeness_stacked = np.vstack(closeness_list)
    M_stacked = np.vstack(M_list)
    year_per_row = np.array(year_per_row)
    labels_per_row = labels_per_row
    n_cases = closeness_stacked.shape[0]
    n_configs = closeness_stacked.shape[1]
    from topography import (
        empirical_config_centers,
        run_pca_on_predictor_space_k,
        distance_from_nearest,
        assignment_margin,
        empirical_centers_in_embedding_space,
        voronoi_grid_2d,
        voronoi_boundary_segments,
        convex_hull_per_config,
    )
    C = empirical_config_centers(M_stacked, closeness_stacked, tau=0.5)
    cases_kd, centers_kd, _pca, _evr = run_pca_on_predictor_space_k(M_stacked, C, n_components=2, random_state=42)
    cases_2d = cases_kd[:, :2]
    centers_2d = centers_kd[:, :2]
    nearest_idx, distance = distance_from_nearest(closeness_stacked)
    _nearest2, second_idx, dist_nearest, dist_second, margin = assignment_margin(closeness_stacked)
    closeness_to_nearest = np.array([closeness_stacked[i, nearest_idx[i]] for i in range(n_cases)])
    show_voronoi_on = (show_voronoi or []) and "voronoi" in (show_voronoi or [])
    voronoi_style = voronoi_style or "boundaries"
    show_hulls_on = (show_hulls or []) and "hulls" in (show_hulls or [])
    show_margin_on = (show_margin or []) and "margin" in (show_margin or [])
    margin_ambiguous = margin < np.percentile(margin, 25) if n_cases >= 4 else np.zeros(n_cases, dtype=bool)
    CONFIG_COLORS = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
        "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    ]

    closeness_to_second_all = 1.0 - dist_second
    def _tooltip_all(i, year, label, detail):
        parts = [label, f"Year: {year}", f"Nearest: C{int(nearest_idx[i])+1}", f"Closeness to nearest: {closeness_to_nearest[i]:.3f}", f"Closeness to 2nd: {closeness_to_second_all[i]:.3f}", f"Margin: {margin[i]:.3f}"]
        return "<br>".join(parts) + (f"<br>{detail}" if detail else "")

    config_definitions = html.Div([
        html.H6("Configurations (union across years)", className="mb-2"),
        html.Ul([
            html.Li([html.Strong(f"C{j+1}: "), html.Code(term)], className="mb-1")
            for j, term in enumerate(global_terms)
        ], className="mb-0"),
    ], className="border rounded p-3 bg-white")
    fig = go.Figure()
    # Voronoi (2D all-years)
    if show_voronoi_on:
        voronoi_centers = empirical_centers_in_embedding_space(cases_2d, nearest_idx, n_configs)
        nan_mask = np.isnan(voronoi_centers[:, 0])
        if np.any(nan_mask):
            voronoi_centers = np.where(nan_mask[:, np.newaxis], centers_2d, voronoi_centers)
        x_min = float(np.nanmin(np.hstack([cases_2d[:, 0], centers_2d[:, 0]])))
        x_max = float(np.nanmax(np.hstack([cases_2d[:, 0], centers_2d[:, 0]])))
        y_min = float(np.nanmin(np.hstack([cases_2d[:, 1], centers_2d[:, 1]])))
        y_max = float(np.nanmax(np.hstack([cases_2d[:, 1], centers_2d[:, 1]])))
        pad_x, pad_y = (x_max - x_min) * 0.1 or 0.1, (y_max - y_min) * 0.1 or 0.1
        x_edges, y_edges, Z = voronoi_grid_2d(x_min - pad_x, x_max + pad_x, y_min - pad_y, y_max + pad_y, voronoi_centers, grid_n=180)
        if voronoi_style == "filled":
            cs = [[i / max(n_configs - 1, 1), CONFIG_COLORS[i % len(CONFIG_COLORS)]] for i in range(n_configs)]
            if n_configs == 1:
                cs = [[0, CONFIG_COLORS[0]], [1, CONFIG_COLORS[0]]]
            fig.add_trace(go.Contour(x=(x_edges[:-1] + x_edges[1:]) / 2, y=(y_edges[:-1] + y_edges[1:]) / 2, z=Z, colorscale=cs, showscale=False, contours=dict(showlines=False, start=-0.5, end=n_configs - 0.5, size=1), opacity=0.25, name="Voronoi"))
        else:
            for (xs, ys) in voronoi_boundary_segments(Z, x_edges, y_edges):
                fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="gray", width=1, dash="dot"), hoverinfo="skip", showlegend=False))
    if show_hulls_on:
        def _hex_rgba(h, a=0.15):
            h = h.lstrip("#")
            return f"rgba({int(h[0:2],16)},{int(h[2:4],16)},{int(h[4:6],16)},{a})"
        hulls = convex_hull_per_config(cases_2d[:, 0], cases_2d[:, 1], nearest_idx, n_configs)
        for j, h in enumerate(hulls):
            if h is not None:
                fig.add_trace(go.Scatter(x=np.append(h[0], h[0][0]), y=np.append(h[1], h[1][0]), mode="lines", line=dict(color=CONFIG_COLORS[j % len(CONFIG_COLORS)], width=1.5, dash="dash"), fill="toself", fillcolor=_hex_rgba(CONFIG_COLORS[j % len(CONFIG_COLORS)]), showlegend=False, hoverinfo="skip"))
    year_to_symbol = {y: _TOPOGRAPHY_YEAR_SYMBOLS[i % len(_TOPOGRAPHY_YEAR_SYMBOLS)] for i, y in enumerate(years)}
    for year in years:
        mask = year_per_row == year
        if not np.any(mask):
            continue
        x_y = cases_2d[mask, 0]
        y_y = cases_2d[mask, 1]
        nearest_y = nearest_idx[mask]
        op = closeness_to_nearest[mask]
        if show_margin_on:
            op = np.where(margin_ambiguous[mask], op * 0.4, op)
        labels_y = [labels_per_row[i] for i in range(n_cases) if mask[i]]
        details_y = [details_per_row[i] for i in range(n_cases) if mask[i]] if details_per_row else [""] * np.sum(mask)
        hover_text = [_tooltip_all(np.where(mask)[0][i], year, labels_y[i], details_y[i] if i < len(details_y) else "") for i in range(len(labels_y))]
        fig.add_trace(go.Scatter(
            x=x_y,
            y=y_y,
            mode="markers",
            marker=dict(
                size=8,
                symbol=year_to_symbol.get(year, "circle"),
                color=[CONFIG_COLORS[int(nearest_y[i]) % len(CONFIG_COLORS)] for i in range(len(nearest_y))],
                opacity=op if (closeness_encoding or "opacity") == "opacity" else 0.9,
                line=dict(width=0.5, color="gray"),
            ),
            text=hover_text,
            hoverinfo="text",
            name=str(year),
        ))
    fig.add_trace(go.Scatter(
        x=centers_2d[:, 0],
        y=centers_2d[:, 1],
        mode="markers+text",
        marker=dict(size=12, symbol="diamond", color="black", line=dict(width=2, color="white")),
        text=[f"C{j+1}" for j in range(n_configs)],
        textposition="top center",
        textfont=dict(size=9),
        hovertext=[f"C{j+1}: {global_terms[j]}" for j in range(n_configs)],
        hoverinfo="text",
        name="Configurations",
    ))
    fig.update_layout(
        title=f"Configurational Topography — All years (shape = year, color = nearest config) — {method.replace('_', ' ').title()}",
        xaxis_title="PC1",
        yaxis_title="PC2",
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        margin=dict(l=60, r=60, t=60, b=60),
        plot_bgcolor="rgba(248,248,248,1)",
        height=600,
    )
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    axis_caption = html.Div([
        html.H6("About the axes", className="mt-3 mb-2"),
        html.P("PC1 and PC2 from PCA on predictor space. Shape = year, color = nearest config (discrete)." + (" Voronoi/hulls in embedded space." if (show_voronoi_on or show_hulls_on) else "") + (" Dim = low margin." if show_margin_on else ""), className="text-muted small"),
    ], className="mt-2 small text-muted")
    footnote = html.P("Voronoi computed in the displayed (embedded) space; true proximity is in the original predictor space.", className="text-muted small mt-2 mb-0") if show_voronoi_on else html.Div()
    return config_definitions, html.Div([dcc.Graph(figure=fig, config={"displayModeBar": True}), axis_caption, footnote]), definitions, best_cases_children


@app.callback(
    [
        Output("topography-config-definitions", "children"),
        Output("topography-plot-container", "children"),
        Output("topography-method-definitions", "children"),
        Output("topography-best-cases", "children"),
        Output("topography-table-columns", "options"),
        Output("topography-export-data-columns", "options"),
    ],
    [
        Input("url", "pathname"),
        Input("topography-method", "value"),
        Input("topography-threshold", "value"),
        Input("topography-color-mode", "value"),
        Input("topography-view-mode", "value"),
        Input("topography-year-slider", "value"),
        Input("topography-2d-3d", "value"),
        Input("topography-closeness-encoding", "value"),
        Input("topography-show-voronoi", "value"),
        Input("topography-voronoi-style", "value"),
        Input("topography-show-hulls", "value"),
        Input("topography-show-margin", "value"),
        Input("topography-table-columns", "value"),
        Input("topography-n-cases", "value"),
        Input("topography-center-mode", "value"),
    ],
    [State("current-run-id", "data"), State("topography-settings", "data"), State("topography-details-by-year", "data")],
)
def topography_plot(
    pathname, method, threshold, color_mode, view_mode, year_slider_value,
    dim_mode, closeness_encoding, show_voronoi, voronoi_style, show_hulls, show_margin,
    table_columns_value,
    n_cases_value,
    center_mode,
    run_id, settings, details_by_year,
):
    """Build config definitions + 2D topography plot + definitions section. Supports categorical: single year (slider) or all years (one plot)."""
    empty = html.Div()
    empty_best = html.Div()
    definitions = _topography_definitions_content(method or "fuzzy_min", center_mode or "empirical")
    if pathname != "/topography/plot" or not run_id or not HAS_TOPGRAPHY or not HAS_PLOTLY:
        if pathname == "/topography/plot" and not run_id:
            return empty, html.P("No run loaded. Load results from the Results page, then open Topography and click View Topography.", className="text-warning"), definitions, empty_best, [], []
        if pathname == "/topography/plot" and (not HAS_TOPGRAPHY or not HAS_PLOTLY):
            return empty, html.P("Missing dependencies: install numpy, scikit-learn, plotly.", className="text-warning"), definitions, empty_best, [], []
        return empty, empty, definitions, empty_best, [], []
    run_dir = _resolve_run_dir(run_id)
    if run_dir is None:
        return empty, html.P("Run directory not found. Load results from the Results page.", className="text-warning"), definitions, empty_best, [], []
    label_col_override = None
    selected_year = None
    # Categorical: single-year (use selected year's run_dir) or all-years (combined plot)
    sum_path = _categorical_summary_path(run_dir)
    if sum_path:
        long_data = _load_topography_categorical(run_id)
        if long_data:
            view_mode = view_mode or "single_year"
            years = long_data["years"]
            year_idx = min(max(0, int(year_slider_value or 0)), len(years) - 1) if years else 0
            selected_year = years[year_idx] if years else None
            if view_mode == "all_years":
                # Build one plot with all years: color = nearest config, shape = year
                try:
                    config_def, plot_html = _topography_plot_all_years(
                        long_data, method, threshold, color_mode, settings, details_by_year or {},
                        dim_mode=dim_mode, closeness_encoding=closeness_encoding,
                        show_voronoi=show_voronoi or [], voronoi_style=voronoi_style,
                        show_hulls=show_hulls or [], show_margin=show_margin or [],
                    )
                    return config_def, plot_html, definitions, empty_best, [], []
                except Exception as e:
                    return empty, html.P(f"Topography error: {e}", className="text-danger"), definitions, empty_best, [], []
            if view_mode == "single_year" and selected_year:
                run_dir = Path(long_data["per_year"][selected_year]["run_dir"])
                label_col_override = (settings or {}).get("label_col_by_year") or {}
                label_col_override = label_col_override.get(selected_year, "")
    spec_path = run_dir / "spec.json"
    solutions_path = run_dir / "solutions.json"
    if not spec_path.exists() or not solutions_path.exists():
        return empty, html.P("Run directory missing spec.json or solutions.json.", className="text-warning"), definitions, empty_best, [], []
    try:
        with open(spec_path, "r") as f:
            spec = json.load(f)
        with open(solutions_path, "r") as f:
            solutions = json.load(f)
    except Exception as e:
        return empty, html.P(f"Error loading run files: {e}", className="text-danger"), definitions, empty_best, [], []
    conditions = spec.get("conditions") or solutions.get("conditions") or []
    par = solutions.get("parsimonious") or {}
    terms_data = par.get("terms") or []
    if not conditions or not terms_data:
        return empty, html.P("No parsimonious solution terms or conditions in this run.", className="text-warning"), definitions, empty_best, [], []
    terms = [t.get("term", "") for t in terms_data if t.get("term")]
    if not terms:
        return empty, html.P("No parsimonious solution terms found.", className="text-warning"), definitions, empty_best, [], []
    # Config definitions block (right above the plot)
    config_definitions = html.Div([
        html.H6("Configurations plotted (parsimonious solution)", className="mb-2"),
        html.Ul([
            html.Li([html.Strong(f"C{j+1}: "), html.Code(term)], className="mb-1")
            for j, term in enumerate(terms)
        ], className="mb-0"),
    ], className="border rounded p-3 bg-white")
    dataset_path = spec.get("dataset")
    if not dataset_path or not Path(dataset_path).exists():
        dataset_path = PROJECT_ROOT / dataset_path if dataset_path else None
    if not dataset_path or not Path(dataset_path).exists():
        return config_definitions, html.P("Dataset file not found.", className="text-warning"), definitions, empty_best, [], []
    try:
        df = pd.read_csv(dataset_path)
    except Exception as e:
        return config_definitions, html.P(f"Error reading dataset: {e}", className="text-danger"), definitions, empty_best, [], []
    missing = [c for c in conditions if c not in df.columns]
    if missing:
        return config_definitions, html.P(f"Dataset missing condition columns: {missing}", className="text-warning"), definitions, empty_best, [], []
    M = df[conditions].values
    configs = parse_config_terms(terms, conditions)
    if not configs:
        return config_definitions, html.P("Could not parse configuration terms.", className="text-warning"), definitions, empty_best, [], []
    method = method or "fuzzy_min"
    dim_mode = dim_mode or "2d"
    use_3d = dim_mode == "3d"
    n_components = 3 if use_3d else 2
    center_mode = center_mode or "empirical"
    try:
        out = compute_topography(M, conditions, configs, method, n_components=n_components, center_mode=center_mode)
    except Exception as e:
        return config_definitions, html.P(f"Topography error: {e}", className="text-danger"), definitions, empty_best, [], []
    cases_2d = out["cases_2d"]
    centers_2d = out["centers_2d"]
    cases_3d = out["cases_3d"]
    centers_3d = out["centers_3d"]
    nearest_idx = out["nearest_idx"]
    distance = out["distance"]
    closeness = out["closeness"]
    dist_nearest = out["dist_nearest"]
    dist_second = out["dist_second"]
    margin = out["margin"]
    top3_idx = out["top3_idx"]
    top3_dist = out["top3_dist"]
    _evr = out.get("explained_variance_ratio")
    evr = np.asarray(_evr) if _evr is not None else np.array([])
    n_configs = closeness.shape[1]
    outcome = spec.get("outcome")
    label_col = label_col_override if label_col_override else ((settings or {}).get("label_col") if settings else None)
    if label_col and label_col in df.columns:
        labels = df[label_col].astype(str).tolist()
    else:
        labels = [f"Case {i+1}" for i in range(len(df))]
    threshold = threshold if threshold is not None else 0.5
    max_closeness = np.max(closeness, axis=1)
    strong = max_closeness >= threshold
    n_cases = len(cases_2d)
    closeness_encoding = closeness_encoding or "opacity"
    show_voronoi_list = show_voronoi or []
    show_voronoi_on = "voronoi" in show_voronoi_list
    voronoi_style = voronoi_style or "boundaries"
    show_hulls_list = show_hulls or []
    show_hulls_on = "hulls" in show_hulls_list
    show_margin_list = show_margin or []
    show_margin_on = "margin" in show_margin_list

    # Closeness to nearest (0–1): used for opacity/size/border
    closeness_to_nearest = np.array([closeness[i, nearest_idx[i]] for i in range(n_cases)])
    # Margin: low margin = ambiguous
    margin_ambiguous = margin < np.percentile(margin, 25) if n_cases >= 4 else np.zeros(n_cases, dtype=bool)
    # Assignment threshold: show only cases with closeness to nearest config >= threshold
    thresh_val = threshold if threshold is not None else 0.5
    show_point = closeness_to_nearest >= thresh_val

    # Closeness to 2nd-nearest (for tooltip and table)
    closeness_to_second = 1.0 - dist_second
    def _tooltip(i: int) -> str:
        parts = [
            labels[i],
            f"Nearest: C{int(nearest_idx[i])+1}",
            f"Closeness to nearest: {closeness_to_nearest[i]:.3f}",
            f"Closeness to 2nd: {closeness_to_second[i]:.3f}",
            f"Margin: {margin[i]:.3f}",
        ]
        top3_parts = []
        for r in range(min(3, n_configs)):
            if top3_idx[i, r] >= 0:
                top3_parts.append(f"C{int(top3_idx[i, r])+1}: {1.0 - top3_dist[i, r]:.3f}")
        if top3_parts:
            parts.append("Top-3 closeness: " + "; ".join(top3_parts))
        return "<br>".join(parts)

    details_by_year = details_by_year or {}
    key = str(selected_year) if selected_year is not None else "_"
    entry = details_by_year.get(key)
    details_data = _resolve_details_data(entry) if entry else None
    if entry and details_data:
        detail_suffixes = _details_hover_suffixes(
            df, details_data, entry.get("match_col_original"), entry.get("match_col_details"), entry.get("hover_columns") or [],
        )
    else:
        detail_suffixes = [""] * n_cases
    hover_text = [_tooltip(i) + (f"<br>{detail_suffixes[i]}" if detail_suffixes[i] else "") for i in range(n_cases)]

    # --- Best-fitting cases per configuration (current dataset / year) ---
    best_cases_children = html.Div()
    table_column_options = []
    if n_cases > 0 and n_configs > 0:
        strong_threshold = threshold if threshold is not None else 0.5
        n_top = max(1, min(100, int(n_cases_value) if n_cases_value is not None else 5))
        outcome_values = None
        if outcome and outcome in df.columns:
            try:
                outcome_values = df[outcome].astype(float).tolist()
            except Exception:
                outcome_values = df[outcome].astype(str).tolist()
        # Columns available for table: base dataset + details hover columns
        all_columns = list(df.columns)
        if entry and entry.get("hover_columns"):
            for c in entry.get("hover_columns"):
                if c not in all_columns:
                    all_columns.append(c)
        detail_rows = []
        if entry and details_data:
            detail_rows = _details_row_values(
                df, details_data,
                entry.get("match_col_original") or "",
                entry.get("match_col_details") or "",
                entry.get("hover_columns") or [],
            )
        else:
            detail_rows = [{}] * n_cases
        default_selected = []
        if label_col and label_col in df.columns:
            default_selected.append(label_col)
        if outcome and outcome in df.columns:
            default_selected.append(outcome)
        selected_cols = (table_columns_value or default_selected) if table_columns_value is not None else default_selected
        selected_cols = [c for c in selected_cols if c in all_columns]
        table_column_options = [{"label": c, "value": c} for c in all_columns]
        # Table is contingent on proximity method and center type. So that numbers change when user toggles Configuration centers:
        # - Ideal: closeness = proximity-method score to the ideal pattern (S_ij).
        # - Empirical: closeness = 1/(1+d) in 2D to the empirical center, so it updates when centers move.
        sections = []
        for j in range(n_configs):
            scores = closeness[:, j]
            above_threshold = scores >= strong_threshold
            # Only cases whose nearest config is j (each case appears in at most one table)
            assigned_to_j = nearest_idx == j
            idx_eligible = np.where(above_threshold & assigned_to_j)[0]
            if not len(idx_eligible):
                sections.append(
                    html.Details([
                        html.Summary(f"▶ Best-fitting cases for C{j+1}", style={"cursor": "pointer", "fontWeight": "bold"}),
                        html.P(f"No cases assigned to this configuration (nearest config is C{j+1}) with closeness ≥ threshold ({strong_threshold}).", className="text-muted small mt-2"),
                    ], className="mb-2")
                )
                continue
            if center_mode == "ideal":
                table_closeness = scores[idx_eligible]
            else:
                dist_2d = np.linalg.norm(cases_2d[idx_eligible] - centers_2d[j], axis=1)
                table_closeness = 1.0 / (1.0 + dist_2d)
            idx_sorted = idx_eligible[np.argsort(-table_closeness)]
            idx_chosen = idx_sorted[:n_top]
            rows = []
            for idx in idx_chosen:
                if idx < 0 or idx >= n_cases:
                    continue
                if center_mode == "ideal":
                    c_val = float(scores[idx])
                else:
                    d_2d = float(np.linalg.norm(cases_2d[idx] - centers_2d[j]))
                    c_val = 1.0 / (1.0 + d_2d)
                row = {
                    "Case label": labels[idx],
                    f"Closeness to C{j+1}": round(c_val, 6) if center_mode == "empirical" else c_val,
                }
                if outcome_values is not None and idx < len(outcome_values):
                    row["Outcome membership"] = outcome_values[idx]
                for col in selected_cols:
                    if col in df.columns:
                        val = df.iloc[idx][col]
                        row[col] = val if (val is not None and (not isinstance(val, float) or not pd.isna(val))) else ""
                    else:
                        row[col] = detail_rows[idx].get(col, "") if idx < len(detail_rows) else ""
                rows.append(row)
            if not rows:
                continue
            columns = [{"name": c, "id": c} for c in rows[0].keys()]
            sections.append(
                html.Details([
                    html.Summary(f"▶ Best-fitting cases for C{j+1}", style={"cursor": "pointer", "fontWeight": "bold"}),
                    dash_table.DataTable(
                        data=rows,
                        columns=columns,
                        page_action="none",
                        style_table={"overflowX": "auto"},
                        style_cell={"textAlign": "left", "padding": "6px 8px"},
                    ),
                ], className="mb-2")
            )
        if sections:
            subtitle = "current dataset"
            if selected_year is not None:
                subtitle = f"year {selected_year}"
            intro_text = (
                f"For each configuration, up to {n_top} cases with closeness ≥ the assignment threshold (currently {strong_threshold}). "
                "Results are sorted by closeness (highest first). The meaning of closeness depends on the Proximity method and Configuration centers selected above. "
                "Use the Assignment threshold slider to change the cutoff. Select columns above from the base dataset or from the details file you attached."
            )
            # Method label for definition text
            _method_labels = {
                "weighted_euclidean": "Weighted Euclidean (distance-based; closeness = 1/(1+D))",
                "fuzzy_min": "Fuzzy membership (min t-norm)",
                "fuzzy_product": "Fuzzy membership (product t-norm)",
                "cosine": "Cosine similarity",
            }
            method_label = _method_labels.get(method or "fuzzy_min", method or "proximity method")
            # Definition: contingent on proximity method and center type. Wording explains why table numbers change with center type.
            if center_mode == "ideal":
                closeness_def = (
                    f"Closeness is measured from the ideal configurational center (the 1/0 target per condition), "
                    f"using the selected proximity method ({method_label})."
                )
            else:
                closeness_def = (
                    "Closeness is measured from the empirical configurational center (the weighted average of matching cases): "
                    "inverse distance in the 2D map, 1/(1+d), so the table updates when you change Configuration centers and the plot centers move."
                )
            closeness_def += " Change the Proximity method to alter how closeness is defined (e.g. set-theoretic, Euclidean, or cosine); change Configuration centers to switch between ideal and empirical—both the plot and this table update."
            # For set-theoretic methods: clarify that condition columns show raw membership; values < 0.5 on a "present" condition are low.
            set_theoretic_note = None
            if method in ("fuzzy_min", "fuzzy_product"):
                set_theoretic_note = html.P(
                    [
                        html.Strong("Reading condition columns: "),
                        "With fuzzy min (or product), closeness to the config is the minimum over conditions. "
                        "The table shows raw membership in each condition. For a condition that is ",
                        html.Em("present"),
                        " in the configuration, a value below 0.5 means the case is \"more out than in\" on that condition. "
                        "Such cases can still appear here because they are among the ",
                        html.Em("closest"),
                        " overall—their config closeness (the min) may still be above the assignment threshold. "
                        "To see only cases that are clearly \"in\" on all present conditions, raise the Assignment threshold (e.g. to 0.5 or higher)."
                    ],
                    className="mb-0 small text-muted mt-2"
                )
            def_blocks = [
                html.H6("Definitions (this table)", className="mt-3 mb-2"),
                html.P([html.Strong("Closeness: "), closeness_def], className="mb-0 small"),
            ]
            if set_theoretic_note is not None:
                def_blocks.append(set_theoretic_note)
            best_cases_children = html.Div([
                html.H5(f"Best-fitting cases ({subtitle})", className="mb-2"),
                html.P(intro_text, className="text-muted small mb-2"),
                *sections,
                html.Div(def_blocks, className="mt-3 pt-2 border-top"),
            ], className="border rounded p-3 bg-white")

    # Discrete palette for configs (Plotly safe distinct colors)
    CONFIG_COLORS = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
        "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    ]

    if use_3d:
        fig = go.Figure()
        # Cases: one trace per config for discrete color, opacity/size by closeness (only points above threshold)
        for j in range(n_configs):
            mask = (nearest_idx == j) & show_point
            if not np.any(mask):
                continue
            op = closeness_to_nearest[mask]
            if show_margin_on:
                op = np.where(margin_ambiguous[mask], op * 0.4, op)
            sz = 10 if closeness_encoding != "size" else (4 + 8 * closeness_to_nearest[mask])
            # Scatter3d only accepts scalar opacity; encode closeness via rgba alpha when using opacity encoding
            hex_c = CONFIG_COLORS[j % len(CONFIG_COLORS)]
            if closeness_encoding == "opacity":
                h = hex_c.lstrip("#")
                r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
                # Clamp alpha to avoid tiny values (e.g. fuzzy product) that Plotly rejects; use decimal format
                min_alpha = 0.08
                marker_color = [f"rgba({r},{g},{b},{max(float(a), min_alpha):.4f})" for a in op]
                marker_opacity = 1
            else:
                marker_color = hex_c
                marker_opacity = 0.9
            sz_val = sz.tolist() if np.ndim(sz) > 0 else int(sz)
            fig.add_trace(go.Scatter3d(
                x=cases_3d[mask, 0].tolist(),
                y=cases_3d[mask, 1].tolist(),
                z=cases_3d[mask, 2].tolist(),
                mode="markers",
                marker=dict(
                    size=sz_val,
                    color=marker_color,
                    opacity=marker_opacity,
                    line=dict(width=2 if closeness_encoding == "border" else 0.5, color="gray"),
                ),
                text=[hover_text[i] for i in range(n_cases) if mask[i]],
                hoverinfo="text",
                name=f"C{j+1}",
            ))
        fig.add_trace(go.Scatter3d(
            x=centers_3d[:, 0],
            y=centers_3d[:, 1],
            z=centers_3d[:, 2],
            mode="markers+text",
            marker=dict(size=12, symbol="diamond", color="black", line=dict(width=2, color="white")),
            text=[f"C{j+1}" for j in range(n_configs)],
            textposition="top center",
            textfont=dict(size=10),
            hovertext=[f"C{j+1}: {terms[j]}" for j in range(len(terms))],
            hoverinfo="text",
            name="Configurations",
        ))
        evr_str = ""
        if len(evr) >= 3:
            evr_str = f" — Variance explained: PC1 {evr[0]:.0%}, PC2 {evr[1]:.0%}, PC3 {evr[2]:.0%}"
        fig.update_layout(
            title=f"Configurational Topography (3D) — {method.replace('_', ' ').title()}{evr_str}",
            scene=dict(
                xaxis_title="PC1",
                yaxis_title="PC2",
                zaxis_title="PC3",
                aspectmode="data",
            ),
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            margin=dict(l=0, r=0, t=60, b=0),
            height=600,
        )
        axis_caption = html.Div([
            html.H6("About the axes", className="mt-3 mb-2"),
            html.P("PC1–PC3 from PCA on predictor space. Color = nearest config; opacity/size = closeness to that config." + (" Dim points = low assignment margin (ambiguous)." if show_margin_on else ""), className="text-muted small mb-0"),
        ], className="border rounded p-3 bg-light")
    else:
        fig = go.Figure()
        # Voronoi background (2D only): use embedding-space centers; fallback to PCA centers where NaN
        voronoi_centers = empirical_centers_in_embedding_space(cases_2d, nearest_idx, n_configs)
        nan_mask = np.isnan(voronoi_centers[:, 0])
        if np.any(nan_mask):
            voronoi_centers = np.where(nan_mask[:, np.newaxis], centers_2d, voronoi_centers)
        x_min, x_max = float(np.nanmin(np.hstack([cases_2d[:, 0], centers_2d[:, 0]]))), float(np.nanmax(np.hstack([cases_2d[:, 0], centers_2d[:, 0]])))
        y_min, y_max = float(np.nanmin(np.hstack([cases_2d[:, 1], centers_2d[:, 1]]))), float(np.nanmax(np.hstack([cases_2d[:, 1], centers_2d[:, 1]])))
        pad_x = (x_max - x_min) * 0.1 or 0.1
        pad_y = (y_max - y_min) * 0.1 or 0.1
        x_min, x_max = x_min - pad_x, x_max + pad_x
        y_min, y_max = y_min - pad_y, y_max + pad_y
        if show_voronoi_on:
            x_edges, y_edges, Z = voronoi_grid_2d(x_min, x_max, y_min, y_max, voronoi_centers, grid_n=180)
            if voronoi_style == "filled":
                cs = []
                for i in range(n_configs):
                    t = i / max(n_configs - 1, 1)
                    cs.append([t, CONFIG_COLORS[i % len(CONFIG_COLORS)]])
                if n_configs == 1:
                    cs = [[0, CONFIG_COLORS[0]], [1, CONFIG_COLORS[0]]]
                fig.add_trace(go.Contour(
                    x=(x_edges[:-1] + x_edges[1:]) / 2,
                    y=(y_edges[:-1] + y_edges[1:]) / 2,
                    z=Z,
                    colorscale=cs,
                    showscale=False,
                    contours=dict(showlines=False, start=-0.5, end=n_configs - 0.5, size=1),
                    opacity=0.25,
                    name="Voronoi",
                ))
            else:
                segments = voronoi_boundary_segments(Z, x_edges, y_edges)
                for (xs, ys) in segments:
                    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="gray", width=1, dash="dot"), hoverinfo="skip", showlegend=False))
        # Hulls (2D): hex to rgba for fill
        def _hex_to_rgba(hex_str: str, alpha: float = 0.15) -> str:
            h = hex_str.lstrip("#")
            r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
            return f"rgba({r},{g},{b},{alpha})"
        if show_hulls_on:
            hulls = convex_hull_per_config(cases_2d[:, 0], cases_2d[:, 1], nearest_idx, n_configs)
            for j, h in enumerate(hulls):
                if h is not None:
                    fig.add_trace(go.Scatter(
                        x=np.append(h[0], h[0][0]),
                        y=np.append(h[1], h[1][0]),
                        mode="lines",
                        line=dict(color=CONFIG_COLORS[j % len(CONFIG_COLORS)], width=1.5, dash="dash"),
                        fill="toself",
                        fillcolor=_hex_to_rgba(CONFIG_COLORS[j % len(CONFIG_COLORS)]),
                        name=f"C{j+1} hull",
                        showlegend=False,
                        hoverinfo="skip",
                    ))
        # Cases: one trace per config (discrete color); only points above assignment threshold
        for j in range(n_configs):
            mask = (nearest_idx == j) & show_point
            if not np.any(mask):
                continue
            op = closeness_to_nearest[mask]
            if show_margin_on:
                op = np.where(margin_ambiguous[mask], op * 0.4, op)
            sz = np.where(strong[mask], 10, 6)
            if closeness_encoding == "size":
                sz = 4 + 8 * closeness_to_nearest[mask]
            border_w = (0.5 + 2 * closeness_to_nearest[mask]) if closeness_encoding == "border" else 0.5
            fig.add_trace(go.Scatter(
                x=cases_2d[mask, 0],
                y=cases_2d[mask, 1],
                mode="markers",
                marker=dict(
                    size=sz,
                    color=CONFIG_COLORS[j % len(CONFIG_COLORS)],
                    opacity=op if closeness_encoding == "opacity" else 0.9,
                    line=dict(width=border_w, color="darkgray"),
                ),
                text=[hover_text[i] for i in range(n_cases) if mask[i]],
                hoverinfo="text",
                name=f"C{j+1}",
            ))
        fig.add_trace(go.Scatter(
            x=centers_2d[:, 0],
            y=centers_2d[:, 1],
            mode="markers+text",
            marker=dict(size=14, symbol="diamond", color="black", line=dict(width=2, color="white")),
            text=[f"C{j+1}" for j in range(len(terms))],
            textposition="top center",
            textfont=dict(size=10),
            hovertext=[f"C{j+1}: {terms[j]}" for j in range(len(terms))],
            hoverinfo="text",
            name="Configurations",
        ))
        fig.update_layout(
            title=f"Configurational Topography — {method.replace('_', ' ').title()}",
            xaxis_title="PC1",
            yaxis_title="PC2",
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=60, r=60, t=60, b=60),
            plot_bgcolor="rgba(248,248,248,1)",
            height=600,
        )
        fig.update_yaxes(scaleanchor="x", scaleratio=1)
        axis_caption = html.Div([
            html.H6("About the axes", className="mt-3 mb-2"),
            html.P([
                "The axes are the first two principal components from a PCA fitted on both cases and configuration centers "
                "in predictor space. Color = nearest config; opacity/size = closeness to that config."
                + (" Dim points = low margin (ambiguous). " if show_margin_on else " ")
                + "Voronoi and hulls are computed in the displayed (embedded) space; true proximity is in the original predictor space."
            ], className="text-muted small mb-0"),
        ], className="border rounded p-3 bg-light")

    footnote = html.P("Voronoi computed in the displayed (embedded) space; true proximity is computed in the original predictor space.", className="text-muted small mt-2 mb-0") if (show_voronoi_on and not use_3d) else html.Div()
    thresh_note = html.P(f"Only cases with closeness to nearest config ≥ {thresh_val} are shown (assignment threshold).", className="text-muted small mb-0")
    legend_note = html.P("Legend: color = config (C1, C2, …); " + {"opacity": "opacity", "size": "size", "border": "border"}[closeness_encoding] + " = closeness to nearest config." + (" Dim points = ambiguous (low margin)." if show_margin_on else ""), className="text-muted small mb-0")
    return config_definitions, html.Div([
        dcc.Graph(figure=fig, config={"displayModeBar": True, "responsive": True}),
        axis_caption,
        thresh_note,
        legend_note,
        footnote,
    ]), definitions, best_cases_children, table_column_options, table_column_options


def _topography_export_load_data(run_id):
    """Load data for export: all years for categorical (single file), one block for cross-sectional.
    Returns list of (df, M, conditions, configs, terms, year_str), with year_str None for cross-sectional."""
    if not run_id or not HAS_TOPGRAPHY:
        return None
    run_dir = _resolve_run_dir(run_id)
    if run_dir is None:
        return None
    out_list = []
    sum_path = _categorical_summary_path(run_dir)
    if sum_path:
        long_data = _load_topography_categorical(run_id)
        if not long_data or not long_data.get("years"):
            return None
        for year_str in long_data["years"]:
            per = long_data.get("per_year") or {}
            info = per.get(year_str)
            if not info:
                continue
            run_dir_y = Path(info["run_dir"])
            spec_path = run_dir_y / "spec.json"
            solutions_path = run_dir_y / "solutions.json"
            if not spec_path.exists() or not solutions_path.exists():
                continue
            try:
                with open(spec_path, "r") as f:
                    spec = json.load(f)
                with open(solutions_path, "r") as f:
                    solutions = json.load(f)
            except Exception:
                continue
            conditions = spec.get("conditions") or solutions.get("conditions") or []
            par = solutions.get("parsimonious") or {}
            terms_data = par.get("terms") or []
            if not conditions or not terms_data:
                continue
            terms = [t.get("term", "") for t in terms_data if t.get("term")]
            if not terms:
                continue
            dataset_path = spec.get("dataset")
            if not dataset_path or not Path(dataset_path).exists():
                dataset_path = PROJECT_ROOT / dataset_path if dataset_path else None
            if not dataset_path or not Path(dataset_path).exists():
                continue
            try:
                df = pd.read_csv(dataset_path)
            except Exception:
                continue
            missing = [c for c in conditions if c not in df.columns]
            if missing:
                continue
            M = df[conditions].values
            configs = parse_config_terms(terms, conditions)
            if not configs:
                continue
            out_list.append((df, M, conditions, configs, terms, year_str))
    else:
        spec_path = run_dir / "spec.json"
        solutions_path = run_dir / "solutions.json"
        if not spec_path.exists() or not solutions_path.exists():
            return None
        try:
            with open(spec_path, "r") as f:
                spec = json.load(f)
            with open(solutions_path, "r") as f:
                solutions = json.load(f)
        except Exception:
            return None
        conditions = spec.get("conditions") or solutions.get("conditions") or []
        par = solutions.get("parsimonious") or {}
        terms_data = par.get("terms") or []
        if not conditions or not terms_data:
            return None
        terms = [t.get("term", "") for t in terms_data if t.get("term")]
        if not terms:
            return None
        dataset_path = spec.get("dataset")
        if not dataset_path or not Path(dataset_path).exists():
            dataset_path = PROJECT_ROOT / dataset_path if dataset_path else None
        if not dataset_path or not Path(dataset_path).exists():
            return None
        try:
            df = pd.read_csv(dataset_path)
        except Exception:
            return None
        missing = [c for c in conditions if c not in df.columns]
        if missing:
            return None
        M = df[conditions].values
        configs = parse_config_terms(terms, conditions)
        if not configs:
            return None
        out_list.append((df, M, conditions, configs, terms, None))
    return out_list if out_list else None


CONFIG_COLORS_TOPOG = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]


def _topography_build_2d_figure_for_export(out, terms, labels, threshold, method):
    """Build 2D Plotly figure for static HTML export (no voronoi/hulls). Returns go.Figure."""
    cases_2d = out["cases_2d"]
    centers_2d = out["centers_2d"]
    closeness = out["closeness"]
    nearest_idx = out["nearest_idx"]
    margin = out["margin"]
    dist_second = out["dist_second"]
    top3_idx = out["top3_idx"]
    top3_dist = out["top3_dist"]
    n_cases = len(cases_2d)
    n_configs = closeness.shape[1]
    closeness_to_nearest = np.array([closeness[i, nearest_idx[i]] for i in range(n_cases)])
    closeness_to_second = 1.0 - dist_second
    margin_ambiguous = margin < np.percentile(margin, 25) if n_cases >= 4 else np.zeros(n_cases, dtype=bool)
    show_point = closeness_to_nearest >= threshold
    thresh_val = threshold

    def _tooltip(i):
        parts = [
            labels[i] if i < len(labels) else f"Case {i+1}",
            f"Nearest: C{int(nearest_idx[i])+1}",
            f"Closeness to nearest: {closeness_to_nearest[i]:.3f}",
            f"Closeness to 2nd: {closeness_to_second[i]:.3f}",
            f"Margin: {margin[i]:.3f}",
        ]
        for r in range(min(3, n_configs)):
            if top3_idx[i, r] >= 0:
                parts.append(f"C{int(top3_idx[i, r])+1}: {1.0 - top3_dist[i, r]:.3f}")
        return "<br>".join(parts)

    hover_text = [_tooltip(i) for i in range(n_cases)]
    strong = np.max(closeness, axis=1) >= threshold

    fig = go.Figure()
    for j in range(n_configs):
        mask = (nearest_idx == j) & show_point
        if not np.any(mask):
            continue
        op = closeness_to_nearest[mask]
        op = np.where(margin_ambiguous[mask], op * 0.4, op)
        sz = np.where(strong[mask], 10, 6)
        fig.add_trace(go.Scatter(
            x=cases_2d[mask, 0],
            y=cases_2d[mask, 1],
            mode="markers",
            marker=dict(
                size=sz,
                color=CONFIG_COLORS_TOPOG[j % len(CONFIG_COLORS_TOPOG)],
                opacity=op,
                line=dict(width=0.5, color="darkgray"),
            ),
            text=[hover_text[i] for i in range(n_cases) if mask[i]],
            hoverinfo="text",
            name=f"C{j+1}",
        ))
    fig.add_trace(go.Scatter(
        x=centers_2d[:, 0],
        y=centers_2d[:, 1],
        mode="markers+text",
        marker=dict(size=14, symbol="diamond", color="black", line=dict(width=2, color="white")),
        text=[f"C{j+1}" for j in range(len(terms))],
        textposition="top center",
        textfont=dict(size=10),
        hovertext=[f"C{j+1}: {terms[j]}" for j in range(len(terms))],
        hoverinfo="text",
        name="Configurations",
    ))
    fig.update_layout(
        title=f"Configurational Topography — {method.replace('_', ' ').title()}",
        xaxis_title="PC1",
        yaxis_title="PC2",
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=60, r=60, t=60, b=60),
        plot_bgcolor="rgba(248,248,248,1)",
        height=600,
    )
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def _topography_build_standalone_html_zip(run_id, method, center_mode, table_columns, export_results, details_by_year=None):
    """Build zip with index.html (plot built in JS from embedded data + threshold/toggles, tables use table_columns) and topography_data.csv.
    If details_by_year is provided, detail-file hover columns are included in plot tooltips and in tables/CSV."""
    if not HAS_TOPGRAPHY:
        return None, None
    blocks = _topography_export_load_data(run_id)
    if not blocks:
        return None, None
    method = method or "fuzzy_min"
    center_mode = center_mode or "empirical"
    export_results = export_results or []
    details_by_year = details_by_year or {}
    # Keys that will appear in blocks (year_str or "_" for cross-sectional)
    block_keys = [year_str if year_str is not None else "_" for _, _, _, _, _, year_str in blocks]
    detail_cols = set()
    for key in block_keys:
        entry = details_by_year.get(key)
        if entry and entry.get("hover_columns"):
            detail_cols.update(entry["hover_columns"])
    all_available_cols = sorted(set().union(*[set(df.columns) for df, *_ in blocks]) | detail_cols)
    table_columns = table_columns or []
    data_cols = [c for c in table_columns if c in all_available_cols]

    closeness_export_text = _topography_closeness_export_text(method, center_mode)
    year_data = {}
    year_keys = []
    csv_rows = []

    for df, M, conditions, configs, terms, year_str in blocks:
        n_cases = len(df)
        n_configs = len(configs)
        try:
            out = compute_topography(M, conditions, configs, method, n_components=2, center_mode=center_mode)
        except Exception:
            continue
        labels = [f"Case {i+1}" for i in range(n_cases)]
        if len(df.columns) > 0:
            for col in df.columns:
                if col and str(col).lower() in ("label", "case", "id", "name", "title"):
                    labels = df[col].astype(str).tolist()
                    break
            else:
                labels = df.iloc[:, 0].astype(str).tolist()
        threshold = 0.5
        config_html = "<ul class=\"config-list\">" + "".join(f"<li><strong>C{j+1}:</strong> {html_escape(terms[j])}</li>" for j in range(len(terms))) + "</ul>"

        key = year_str if year_str is not None else "_"
        entry = details_by_year.get(key)
        details_data = _resolve_details_data(entry) if entry else None
        if entry and details_data:
            detail_suffixes = _details_hover_suffixes(
                df, details_data, entry.get("match_col_original") or "", entry.get("match_col_details") or "", entry.get("hover_columns") or []
            )
            detail_rows = _details_row_values(
                df, details_data, entry.get("match_col_original") or "", entry.get("match_col_details") or "", entry.get("hover_columns") or []
            )
        else:
            detail_suffixes = [""] * n_cases
            detail_rows = [{}] * n_cases

        closeness = out["closeness"]
        nearest_idx = out["nearest_idx"]
        cases_2d = out["cases_2d"]
        centers_2d = out["centers_2d"]
        margin = out["margin"]
        strong_threshold = threshold
        closeness_to_nearest = np.array([closeness[i, nearest_idx[i]] for i in range(n_cases)])
        dist_second = out["dist_second"]
        closeness_to_second = 1.0 - dist_second

        # Build plot data for JS (so we can redraw with threshold/toggles)
        plot_data = {
            "cases_2d": cases_2d.tolist(),
            "centers_2d": centers_2d.tolist(),
            "terms": terms,
            "nearest_idx": nearest_idx.astype(int).tolist(),
            "closeness_to_nearest": closeness_to_nearest.tolist(),
            "closeness_to_second": closeness_to_second.tolist(),
            "margin": margin.tolist(),
            "labels": labels,
            "n_configs": n_configs,
            "method": method,
            "hoverDetails": detail_suffixes,
        }
        # Voronoi segments and hulls for toggles
        try:
            voronoi_centers = empirical_centers_in_embedding_space(cases_2d, nearest_idx, n_configs)
            nan_mask = np.isnan(voronoi_centers[:, 0])
            if np.any(nan_mask):
                voronoi_centers = np.where(nan_mask[:, np.newaxis], centers_2d, voronoi_centers)
            x_min = float(np.nanmin(np.hstack([cases_2d[:, 0], centers_2d[:, 0]])))
            x_max = float(np.nanmax(np.hstack([cases_2d[:, 0], centers_2d[:, 0]])))
            y_min = float(np.nanmin(np.hstack([cases_2d[:, 1], centers_2d[:, 1]])))
            y_max = float(np.nanmax(np.hstack([cases_2d[:, 1], centers_2d[:, 1]])))
            pad_x = (x_max - x_min) * 0.1 or 0.1
            pad_y = (y_max - y_min) * 0.1 or 0.1
            x_edges, y_edges, Z = voronoi_grid_2d(x_min - pad_x, x_max + pad_x, y_min - pad_y, y_max + pad_y, voronoi_centers, grid_n=120)
            segments = voronoi_boundary_segments(Z, x_edges, y_edges)
            plot_data["voronoi_segments"] = [{"x": xs.tolist(), "y": ys.tolist()} for (xs, ys) in segments]
            hulls = convex_hull_per_config(cases_2d[:, 0], cases_2d[:, 1], nearest_idx, n_configs)
            plot_data["hulls"] = []
            for h in hulls:
                if h is not None:
                    plot_data["hulls"].append({"x": np.append(h[0], h[0][0]).tolist(), "y": np.append(h[1], h[1][0]).tolist()})
                else:
                    plot_data["hulls"].append(None)
        except Exception:
            plot_data["voronoi_segments"] = []
            plot_data["hulls"] = []
        # Build table data per config: only cases assigned to that config (nearest == j), all columns
        table_configs = []
        for j in range(n_configs):
            scores = closeness[:, j]
            above = scores >= strong_threshold
            assigned_to_j = nearest_idx == j
            idx_eligible = np.where(above & assigned_to_j)[0]
            if len(idx_eligible) == 0:
                table_configs.append({"term": terms[j] if j < len(terms) else "", "columns": [], "rows": []})
                continue
            idx_sorted = idx_eligible[np.argsort(-scores[idx_eligible])]
            col_order = ["Case label", f"Closeness to C{j+1}"]
            col_order.extend([c for c in data_cols if c not in col_order])
            if "nearest_margin" in export_results:
                col_order.extend(["closeness_to_nearest", "margin"])
            if "cases_2d" in export_results:
                col_order.extend(["PC1", "PC2"])
            rows = []
            for idx in idx_sorted:
                row = {"Case label": labels[idx] if idx < len(labels) else f"Case {idx+1}", f"Closeness to C{j+1}": float(scores[idx])}
                for c in data_cols:
                    if c in row:
                        continue
                    if c in df.columns:
                        v = df.iloc[idx][c]
                        row[c] = v if (v is not None and (not isinstance(v, float) or not pd.isna(v))) else ""
                    else:
                        row[c] = detail_rows[idx].get(c, "") if idx < len(detail_rows) else ""
                if "nearest_margin" in export_results:
                    row["closeness_to_nearest"] = float(closeness_to_nearest[idx])
                    row["margin"] = float(out["margin"][idx])
                if "cases_2d" in export_results:
                    row["PC1"] = float(cases_2d[idx, 0])
                    row["PC2"] = float(cases_2d[idx, 1])
                rows.append(row)
            table_configs.append({"term": terms[j] if j < len(terms) else "", "columns": col_order, "rows": rows})

        key = year_str if year_str is not None else "_"
        year_keys.append(key)
        year_data[key] = {"plotData": plot_data, "configHtml": config_html, "tableConfigs": table_configs}

        closeness_to_nearest = np.array([closeness[i, nearest_idx[i]] for i in range(n_cases)])
        for i in range(n_cases):
            j_nearest = int(nearest_idx[i])
            exact_term = terms[j_nearest] if 0 <= j_nearest < len(terms) else ""
            row = {"configuration": exact_term, "nearest_configuration": exact_term, "year": year_str or ""}
            for c in data_cols:
                if c in df.columns:
                    v = df.iloc[i][c]
                    row[c] = v if (v is not None and (not isinstance(v, float) or not pd.isna(v))) else ""
                else:
                    row[c] = detail_rows[i].get(c, "") if i < len(detail_rows) else ""
            if "closeness_configs" in export_results:
                for j in range(n_configs):
                    row[f"closeness_C{j+1}"] = closeness[i, j]
            if "nearest_margin" in export_results:
                row["closeness_to_nearest"] = closeness_to_nearest[i]
                row["margin"] = out["margin"][i]
            if "cases_2d" in export_results:
                row["PC1"] = out["cases_2d"][i, 0]
                row["PC2"] = out["cases_2d"][i, 1]
            csv_rows.append(row)

    if not year_data:
        return None, None

    year_data_json = json.dumps(year_data, ensure_ascii=False, default=str)
    year_data_json = year_data_json.replace("</script>", "<\\/script>")
    year_keys_json = json.dumps(year_keys)

    html_content = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Configurational Topography – fsQCA</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>
  body { font-family: system-ui, sans-serif; margin: 1rem 2rem; max-width: 1200px; }
  h1 { font-size: 1.5rem; }
  .config-list { list-style: none; padding-left: 0; }
  .data-table { border-collapse: collapse; width: 100%; margin-top: 0.5rem; }
  .data-table th, .data-table td { border: 1px solid #ddd; padding: 6px 10px; text-align: left; }
  .data-table th { background: #f5f5f5; }
  #plotDiv { width: 100%; height: 600px; margin: 1rem 0; }
  #tableSection { margin-top: 2rem; }
  .config-details { margin-bottom: 1rem; }
  .config-details summary { cursor: pointer; font-weight: bold; }
  .muted { color: #6c757d; font-size: 0.9rem; }
  select { padding: 6px 12px; font-size: 1rem; margin-right: 1rem; }
  .controls { margin-bottom: 1rem; }
</style>
</head>
<body>
<h1>Configurational Topography</h1>
<p>Generated by fsQCA. Open this file in a browser; no server required.</p>
<p class="muted"><strong>How closeness is computed in this export:</strong> """ + html_escape(closeness_export_text) + """</p>
<div class="controls">
""" + ('''<label>Year: <select id="yearSelect"></select></label>
''' if len(year_keys) > 1 else "") + """<label>Assignment threshold: <select id="thresholdSelect"><option value="0">0</option><option value="0.1">0.1</option><option value="0.2">0.2</option><option value="0.3">0.3</option><option value="0.4">0.4</option><option value="0.5" selected>0.5</option><option value="0.6">0.6</option><option value="0.7">0.7</option><option value="0.8">0.8</option><option value="0.9">0.9</option><option value="1">1</option></select></label>
<label><input type="checkbox" id="voronoiCheck"> Voronoi</label>
<label><input type="checkbox" id="hullsCheck"> Hulls</label>
<label><input type="checkbox" id="marginCheck"> Dim ambiguous (low margin)</label>
<label>Cases per configuration: <select id="nTopSelect"><option value="3">3</option><option value="5" selected>5</option><option value="10">10</option><option value="15">15</option><option value="20">20</option><option value="25">25</option><option value="50">50</option></select></label>
</div>
<div id="configDefinitions"></div>
<div id="plotDiv"></div>
<div id="tableSection">
  <h3>Best-fitting cases</h3>
  <p class="muted">Each case appears only in its nearest configuration. Expand a section to see the table.</p>
  <div id="tableContainer"></div>
</div>

<script type="application/json" id="yearDataJson">""" + year_data_json + """</script>
<script>
(function() {
  var CONFIG_COLORS = ['#1f77b4','#ff7f0e','#2ca02c','#d62728','#9467bd','#8c564b','#e377c2','#7f7f7f','#bcbd22','#17becf'];
  var yearData = JSON.parse(document.getElementById('yearDataJson').textContent);
  var yearKeys = """ + year_keys_json + """;
  var currentYearKey = yearKeys[0];

  function buildPlotFromData(plotData, threshold, showVoronoi, showHulls, dimMargin) {
    var cases_2d = plotData.cases_2d, centers_2d = plotData.centers_2d, terms = plotData.terms;
    var nearest_idx = plotData.nearest_idx, closeness_to_nearest = plotData.closeness_to_nearest;
    var margin = plotData.margin, labels = plotData.labels, n_configs = plotData.n_configs;
    var hoverDetails = plotData.hoverDetails || [];
    var n_cases = cases_2d.length;
    var show_point = closeness_to_nearest.map(function(c){ return c >= threshold; });
    var margin_amb = [];
    if (n_cases >= 4 && margin.length) {
      var sorted = margin.slice().sort(function(a,b){ return a-b; });
      var q25 = sorted[Math.floor(n_cases * 0.25)];
      for (var i = 0; i < n_cases; i++) margin_amb.push(margin[i] < q25);
    } else { for (var i = 0; i < n_cases; i++) margin_amb.push(false); }
    var data = [];
    if (showVoronoi && plotData.voronoi_segments && plotData.voronoi_segments.length) {
      plotData.voronoi_segments.forEach(function(seg) {
        data.push({ x: seg.x, y: seg.y, mode: 'lines', line: { color: 'gray', width: 1, dash: 'dot' }, hoverinfo: 'skip', showlegend: false });
      });
    }
    if (showHulls && plotData.hulls) {
      plotData.hulls.forEach(function(h, j) {
        if (h) data.push({ x: h.x, y: h.y, mode: 'lines', line: { color: CONFIG_COLORS[j % CONFIG_COLORS.length], width: 1.5, dash: 'dash' }, fill: 'toself', fillcolor: 'rgba(0,0,0,0.05)', hoverinfo: 'skip', showlegend: false });
      });
    }
    for (var j = 0; j < n_configs; j++) {
      var x = [], y = [], text = [], op = [];
      for (var i = 0; i < n_cases; i++) {
        if (nearest_idx[i] !== j || !show_point[i]) continue;
        x.push(cases_2d[i][0]); y.push(cases_2d[i][1]);
        var t = (labels[i] || 'Case ' + (i+1)) + '<br>Nearest: C' + (j+1) + '<br>Closeness: ' + closeness_to_nearest[i].toFixed(3) + '<br>Margin: ' + margin[i].toFixed(3) + (hoverDetails[i] ? '<br>' + hoverDetails[i] : '');
        text.push(t);
        var o = dimMargin && margin_amb[i] ? closeness_to_nearest[i] * 0.4 : closeness_to_nearest[i];
        op.push(o);
      }
      if (x.length) data.push({ x: x, y: y, mode: 'markers', marker: { size: 10, color: CONFIG_COLORS[j % CONFIG_COLORS.length], opacity: op, line: { width: 0.5, color: 'darkgray' } }, text: text, hoverinfo: 'text', name: 'C' + (j+1) });
    }
    var cx = centers_2d.map(function(c){ return c[0]; });
    var cy = centers_2d.map(function(c){ return c[1]; });
    data.push({ x: cx, y: cy, mode: 'markers+text', marker: { size: 14, symbol: 'diamond', color: 'black', line: { width: 2, color: 'white' } }, text: terms.map(function(_,j){ return 'C' + (j+1); }), textposition: 'top center', textfont: { size: 10 }, hovertext: terms.map(function(t,j){ return 'C' + (j+1) + ': ' + t; }), hoverinfo: 'text', name: 'Configurations' });
    var layout = { title: 'Configurational Topography', xaxis: { title: 'PC1' }, yaxis: { title: 'PC2', scaleanchor: 'x', scaleratio: 1 }, showlegend: true, legend: { orientation: 'h', yanchor: 'bottom', y: 1.02 }, margin: { l: 60, r: 60, t: 60, b: 60 }, plot_bgcolor: 'rgba(248,248,248,1)', height: 600 };
    return { data: data, layout: layout };
  }

  function escapeCell(v) {
    if (v === undefined || v === null) return '';
    return String(v).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }
  function buildTablesHtml(tableConfigs, nTop) {
    var html = [];
    (tableConfigs || []).forEach(function(cfg, j) {
      var rows = (cfg.rows || []).slice(0, nTop);
      var cols = cfg.columns || [];
      if (cols.length === 0 && rows.length === 0) {
        html.push('<details class="config-details"><summary>Best-fitting cases for C' + (j+1) + '</summary><p class="muted">No cases assigned to this configuration.</p></details>');
        return;
      }
      html.push('<details class="config-details"><summary>Best-fitting cases for C' + (j+1) + '</summary><table class="data-table"><thead><tr>');
      cols.forEach(function(col) { html.push('<th>' + escapeCell(col) + '</th>'); });
      html.push('</tr></thead><tbody>');
      rows.forEach(function(row) {
        html.push('<tr>');
        cols.forEach(function(col) { html.push('<td>' + escapeCell(row[col]) + '</td>'); });
        html.push('</tr>');
      });
      html.push('</tbody></table></details>');
    });
    return html.join('');
  }

  function redrawPlot() {
    var d = yearData[currentYearKey];
    if (!d || !d.plotData) return;
    var th = parseFloat(document.getElementById('thresholdSelect').value, 10) || 0.5;
    var showV = document.getElementById('voronoiCheck').checked;
    var showH = document.getElementById('hullsCheck').checked;
    var dimM = document.getElementById('marginCheck').checked;
    var fig = buildPlotFromData(d.plotData, th, showV, showH, dimM);
    try { Plotly.react(document.getElementById('plotDiv'), fig.data, fig.layout, { responsive: true }); } catch (e) { console.error(e); }
  }

  function renderYear(key) {
    currentYearKey = key;
    var d = yearData[key];
    if (!d) return;
    var configEl = document.getElementById('configDefinitions');
    var tableEl = document.getElementById('tableContainer');
    var plotEl = document.getElementById('plotDiv');
    if (configEl) configEl.innerHTML = '<h3>Configurations (parsimonious solution)</h3>' + (d.configHtml || '');
    if (tableEl) {
      var nTop = parseInt(document.getElementById('nTopSelect').value, 10) || 10;
      tableEl.innerHTML = buildTablesHtml(d.tableConfigs || [], nTop);
    }
    redrawPlot();
  }

  var yearSel = document.getElementById('yearSelect');
  if (yearSel && yearKeys.length > 1) {
    yearKeys.forEach(function(k) { var opt = document.createElement('option'); opt.value = k; opt.textContent = k === '_' ? 'Cross-sectional' : k; yearSel.appendChild(opt); });
    yearSel.onchange = function() { renderYear(yearSel.value); };
  }
  document.getElementById('thresholdSelect').onchange = redrawPlot;
  document.getElementById('voronoiCheck').onchange = redrawPlot;
  document.getElementById('hullsCheck').onchange = redrawPlot;
  document.getElementById('marginCheck').onchange = redrawPlot;
  document.getElementById('nTopSelect').onchange = function() { renderYear(currentYearKey); };
  renderYear(yearKeys[0]);
})();
</script>
</body>
</html>"""

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("index.html", html_content.encode("utf-8"))
        if csv_rows:
            export_df = pd.DataFrame(csv_rows)
            csv_str = export_df.to_csv(index=False, encoding="utf-8")
            comment_line = "# " + closeness_export_text.replace("\n", " ").strip() + "\n"
            zf.writestr("topography_data.csv", (comment_line + csv_str).encode("utf-8"))
    buf.seek(0)
    zip_bytes = buf.getvalue()
    filename = "topography_standalone.zip"
    return zip_bytes, filename


@app.callback(
    Output("topography-export-download", "data"),
    Input("topography-export-btn", "n_clicks"),
    [
        State("current-run-id", "data"),
        State("topography-method", "value"),
        State("topography-center-mode", "value"),
        State("topography-view-mode", "value"),
        State("topography-year-slider", "value"),
        State("topography-settings", "data"),
        State("topography-export-data-columns", "value"),
        State("topography-export-results", "value"),
        State("topography-details-by-year", "data"),
    ],
    prevent_initial_call=True,
)
def topography_export_csv(n_clicks, run_id, method, center_mode, view_mode, year_slider_value, settings, export_data_cols, export_results, details_by_year):
    """Build single CSV from all years (categorical) or single run; panel of configuration and year. Includes detail-file columns when provided."""
    if not n_clicks or not run_id or not HAS_TOPGRAPHY:
        return dash.no_update
    blocks = _topography_export_load_data(run_id)
    if not blocks:
        return dash.no_update
    method = method or "fuzzy_min"
    center_mode = center_mode or "empirical"
    export_data_cols = export_data_cols or []
    export_results = export_results or []
    details_by_year = details_by_year or {}
    block_keys = [year_str if year_str is not None else "_" for _, _, _, _, _, year_str in blocks]
    detail_cols = set()
    for key in block_keys:
        entry = details_by_year.get(key)
        if entry and entry.get("hover_columns"):
            detail_cols.update(entry["hover_columns"])
    all_available_cols = sorted(set().union(*[set(df.columns) for df, *_ in blocks]) | detail_cols)
    data_cols = [c for c in export_data_cols if c in all_available_cols] if export_data_cols else all_available_cols

    method_prefix = {"weighted_euclidean": "we", "fuzzy_min": "fm", "fuzzy_product": "fp", "cosine": "cos"}
    closeness_export_text = _topography_closeness_export_text(method, center_mode)
    rows = []
    for df, M, conditions, configs, terms, year_str in blocks:
        n_cases = len(df)
        n_configs = len(configs)
        try:
            out = compute_topography(M, conditions, configs, method, n_components=2, center_mode=center_mode)
        except Exception:
            continue
        closeness = out["closeness"]
        nearest_idx = out["nearest_idx"]
        dist_second = out["dist_second"]
        margin = out["margin"]
        top3_idx = out["top3_idx"]
        top3_dist = out["top3_dist"]
        cases_2d = out["cases_2d"]
        closeness_to_nearest = np.array([closeness[i, nearest_idx[i]] for i in range(n_cases)])
        closeness_to_second = 1.0 - dist_second

        key = year_str if year_str is not None else "_"
        entry = details_by_year.get(key)
        details_data = _resolve_details_data(entry) if entry else None
        if entry and details_data:
            detail_rows = _details_row_values(
                df, details_data, entry.get("match_col_original") or "", entry.get("match_col_details") or "", entry.get("hover_columns") or []
            )
        else:
            detail_rows = [{}] * n_cases

        all_method_closeness = {}
        if "all_methods" in export_results:
            for m in ["weighted_euclidean", "fuzzy_min", "fuzzy_product", "cosine"]:
                try:
                    all_method_closeness[m] = proximity_matrix(M, configs, conditions, m)
                except Exception:
                    pass

        for i in range(n_cases):
            row = {}
            j_nearest = int(nearest_idx[i])
            exact_term = terms[j_nearest] if 0 <= j_nearest < len(terms) else ""
            row["configuration"] = exact_term
            row["nearest_configuration"] = exact_term
            row["year"] = year_str if year_str is not None else ""
            for c in data_cols:
                if c in df.columns:
                    val = df.iloc[i][c]
                    row[c] = val if (val is not None and (not isinstance(val, float) or not pd.isna(val))) else ""
                else:
                    row[c] = detail_rows[i].get(c, "") if i < len(detail_rows) else ""
            if "closeness_configs" in export_results:
                for j in range(n_configs):
                    row[f"closeness_C{j+1}"] = closeness[i, j]
            if "nearest_margin" in export_results:
                row["closeness_to_nearest"] = closeness_to_nearest[i]
                row["closeness_to_second"] = closeness_to_second[i]
                row["margin"] = margin[i]
            if "cases_2d" in export_results:
                row["PC1"] = cases_2d[i, 0]
                row["PC2"] = cases_2d[i, 1]
            if "top3" in export_results:
                for r in range(3):
                    k = int(top3_idx[i, r])
                    row[f"top3_config_{r+1}"] = terms[k] if 0 <= k < len(terms) else ""
                    row[f"top3_closeness_{r+1}"] = (1.0 - top3_dist[i, r]) if top3_idx[i, r] >= 0 else ""
            for m, cm in all_method_closeness.items():
                for j in range(n_configs):
                    prefix = method_prefix.get(m, m[:3])
                    row[f"closeness_{prefix}_C{j+1}"] = cm[i, j]
            rows.append(row)

    if not rows:
        return dash.no_update
    export_df = pd.DataFrame(rows)
    csv_str = export_df.to_csv(index=False, encoding="utf-8")
    # Prepend a comment line describing how closeness is computed (CSV readers typically ignore lines starting with #)
    comment_line = "# " + closeness_export_text.replace("\n", " ").strip() + "\n"
    csv_str = comment_line + csv_str
    filename = "topography_export_categorical.csv" if len(blocks) > 1 else "topography_export.csv"
    return dict(content=csv_str, filename=filename)


@app.callback(
    Output("topography-save-html-download", "data"),
    Input("topography-save-html-btn", "n_clicks"),
    [
        State("current-run-id", "data"),
        State("topography-method", "value"),
        State("topography-center-mode", "value"),
        State("topography-table-columns", "value"),
        State("topography-export-results", "value"),
        State("topography-details-by-year", "data"),
    ],
    prevent_initial_call=True,
)
def topography_save_html_zip(n_clicks, run_id, method, center_mode, table_columns, export_results, details_by_year):
    """Build zip with standalone index.html (plot from embedded data + threshold/toggles, tables use selected table columns) and topography_data.csv. Includes detail-file data when provided."""
    if not n_clicks or not run_id or not HAS_TOPGRAPHY:
        return dash.no_update
    zip_bytes, filename = _topography_build_standalone_html_zip(run_id, method, center_mode, table_columns, export_results, details_by_year)
    if zip_bytes is None:
        return dash.no_update
    return dict(content=base64.b64encode(zip_bytes).decode("ascii"), filename=filename, base64=True)


@app.callback(Output('nav-links-container', 'children'), [Input('url', 'pathname')])
def render_nav_links(pathname):
    """Render top nav: Home, About."""
    pathname = pathname or "/"
    parts = [
        dcc.Link(APP_NAME, href="/", className="fw-bold text-dark text-decoration-none me-4", style={"fontSize": "1.1rem"}),
    ]
    for s in TOP_NAV:
        is_active = (
            s["path"] == pathname
            or (s["path"] == "/" and pathname in (None, "", "/"))
            or (s["path"] == "/about" and pathname and pathname.startswith("/about"))
        )
        if is_active:
            classes = "text-decoration-none px-2 py-1 rounded bg-primary text-white"
        else:
            classes = "text-decoration-none px-2 py-1 rounded text-dark"
        parts.append(
            dcc.Link(s["label"], href=s["path"], className=classes, style={"fontSize": "0.9rem"})
        )
    return html.Div(parts, className="d-flex flex-wrap align-items-center", style={"gap": "0.35rem"})


ANALYSIS_PATHS = {"/data", "/descriptives", "/variables", "/truth-table", "/parameters", "/run", "/results", "/categorical", "/topography"}

@app.callback(
    [Output('step-ribbon-container', 'children'), Output('step-ribbon-container', 'style')],
    [Input('url', 'pathname'), Input('analysis-mode', 'data')]
)
def render_step_ribbon(pathname, analysis_mode):
    """Show step ribbon (6 steps + Topography) only when analysis mode is set and on an analysis page."""
    pathname = (pathname or "").rstrip("/") or "/"
    on_analysis_page = pathname in ANALYSIS_PATHS or (pathname and pathname.startswith("/topography/"))
    if not analysis_mode or analysis_mode not in ("cross_sectional", "categorical") or not on_analysis_page:
        return html.Div(), {"display": "none"}
    pathname = pathname or "/"
    parts = []
    for s in STEP_NAV:
        is_active = (
            s["path"] == pathname
            or (s["path"] == "/topography" and pathname and pathname.startswith("/topography"))
            or (s["path"] == "/results" and pathname == "/categorical")
        )
        if is_active:
            classes = "text-decoration-none px-2 py-1 rounded bg-secondary text-white"
        else:
            classes = "text-decoration-none px-2 py-1 rounded text-body"
        parts.append(
            dcc.Link(s["label"], href=s["path"], className=classes, style={"fontSize": "0.85rem"})
        )
    ribbon = html.Nav([
        html.Div(
            parts,
            className="container d-flex flex-wrap align-items-center py-2",
            style={"gap": "0.35rem", "fontSize": "0.9rem"}
        ),
    ], className="bg-white border-bottom")
    return ribbon, {"display": "block"}


@app.callback(Output('step-output-visible', 'data'), [Input('url', 'pathname')])
def set_step_output_visible(pathname):
    """Store which step block to show; used for run/results. /categorical shows Results content (one tab only)."""
    p = (pathname or '').strip('/') or pathname
    if pathname == '/run' or p == 'run':
        return 'run'
    if pathname == '/results' or p == 'results' or pathname == '/categorical':
        return 'results'
    return None


@app.callback(
    [
        Output('tt-output-wrapper', 'style'),
        Output('run-output-wrapper', 'style'),
        Output('results-output-wrapper', 'style'),
        Output('categorical-data-outputs', 'style'),
        Output('cross-sectional-data-outputs', 'style'),
        Output('categorical-outputs-wrapper', 'style'),
        Output('variables-step-wrapper', 'style'),
        Output('variables-column-notice', 'style'),
        Output('descriptives-step-wrapper', 'style'),
        Output('topography-setup-wrapper', 'style'),
    ],
    [Input('url', 'pathname'), Input('step-output-visible', 'data')],
    [State('analysis-mode', 'data')],
)
def show_output_wrappers(pathname, step, analysis_mode):
    """Show step 3 / run / results block. Categorical data list only on /data when categorical. No separate Categorical tab — /categorical shows Results. Topography setup only on /topography."""
    show = {'display': 'block'}
    hide = {'display': 'none'}
    # Step 3: drive directly from pathname so truth table wrapper always shows when URL is /truth-table
    on_truth = pathname == '/truth-table' or (pathname or '').strip('/') == 'truth-table'
    if on_truth:
        tt_style = show
    else:
        tt_style = hide
    # Categorical data list/button: visible only on /data when mode is categorical
    long_data_style = show if (pathname == '/data' and analysis_mode == 'categorical') else hide
    # Cross-sectional upload: visible only on /data when mode is cross-sectional (persistent to avoid unmount)
    cross_data_style = show if (pathname == '/data' and analysis_mode == 'cross_sectional') else hide
    # No separate Categorical tab; categorical results are on the Results page
    long_page_style = hide
    # Variables step (dropdowns + button) and column notice: visible only on /variables
    on_variables = pathname == '/variables'
    variables_step_style = show if on_variables else hide
    variables_notice_style = show if on_variables else hide
    # Descriptives step: visible only on /descriptives
    on_descriptives = pathname == '/descriptives'
    descriptives_step_style = show if on_descriptives else hide
    # Topography setup: visible only on /topography (wrapper always in layout for callback Outputs)
    topography_style = show if pathname == '/topography' else hide
    # Run and results from Store (set by pathname)
    if step == 'run':
        return tt_style, show, hide, long_data_style, cross_data_style, long_page_style, variables_step_style, variables_notice_style, descriptives_step_style, topography_style
    if step == 'results':
        return tt_style, hide, show, long_data_style, cross_data_style, long_page_style, variables_step_style, variables_notice_style, descriptives_step_style, topography_style
    return tt_style, hide, hide, long_data_style, cross_data_style, long_page_style, variables_step_style, variables_notice_style, descriptives_step_style, topography_style


@app.callback(
    Output("url", "pathname", allow_duplicate=True),
    Input("url", "pathname"),
    prevent_initial_call="initial_duplicate",
)
def redirect_legacy_longitudinal_urls(pathname):
    """Old bookmarks: /longitudinal and /about/longitudinal → categorical routes."""
    if pathname == "/longitudinal":
        return "/categorical"
    if pathname == "/about/longitudinal":
        return "/about/categorical"
    return dash.no_update


@app.callback(Output('page-content', 'children'), [Input('url', 'pathname')], [State('analysis-mode', 'data')])
def display_page(pathname, mode):
    # Normalize: None, empty, or trailing slash so root and / always work
    p = (pathname or "").strip().rstrip("/") or "/"
    if p != "/" and not p.startswith("/"):
        p = "/" + p
    if p == "/" or pathname is None or pathname == "" or pathname == "/":
        return create_entry_page()
    elif p == "/data":
        if mode is None:
            return create_entry_page()  # Same as Home: show analysis type selection
        return create_data_page(mode)
    elif p == "/descriptives":
        return create_descriptives_page(mode)
    elif p == "/variables":
        return create_variables_page(mode)
    elif p == "/truth-table":
        return create_truth_table_page(mode)
    elif p == "/parameters":
        return create_parameters_page(mode)
    elif p == "/run":
        return create_run_page(mode)
    elif p == "/results":
        return create_results_page(mode)
    elif p == "/topography":
        return html.Div()  # Content is in topography-setup-wrapper (always in layout, shown by callback)
    elif p == "/topography/plot":
        return create_topography_plot_page()
    elif p == "/categorical":
        return create_results_page(mode)  # one tab only: categorical results live on Results page
    elif p == "/about" or p == "/about/":
        return create_about_overview()
    elif p == "/about/cross-sectional":
        return create_about_cross_sectional()
    elif p == "/about/categorical":
        return create_about_categorical()
    elif p == "/about/topography":
        return create_about_topography()
    # Unknown path: show home instead of 404 so app always loads
    return create_entry_page()


@app.callback(
    [
        Output('categorical-content', 'children'),
        Output('categorical-table', 'children'),
        Output('robustness-scores', 'children'),
        Output('categorical-recent-ids', 'data'),
    ],
    [Input('url', 'pathname'), Input('current-run-id', 'data')],
)
def fill_categorical_page(pathname, run_id):
    """When on /categorical: show comparison table if run_id is a categorical batch, else show prompt and recent ops."""
    if pathname != '/categorical':
        return dash.no_update, dash.no_update, dash.no_update, []
    recent_ops = load_recent_operations("categorical")
    recent_ids = [op.get("run_id") for op in recent_ops if op.get("run_id")]
    if not run_id:
        content = html.P("No categorical run loaded. Run a categorical analysis (Data: 2+ files with category values → … → Run), open a run from Results, or choose a recent run below.", className="text-muted")
        recent_buttons = [
            html.Div([
                dbc.Button(f"Open: {op.get('label', op.get('run_id', '?'))[:50]}", id={"type": "btn-recent-long", "index": i}, color="outline-primary", size="sm", className="me-2 mb-2"),
            ]) for i, op in enumerate(recent_ops) if op.get("run_id")
        ] if recent_ops else [html.P("No recent categorical runs.", className="text-muted small")]
        table = html.Div(recent_buttons)
        return content, table, html.Div(), recent_ids
    run_dir = _resolve_run_dir(run_id)
    if run_dir is None:
        content = html.P("Run directory not found. Open a categorical run from the list below.", className="text-muted")
        recent_buttons = [
            html.Div([dbc.Button(f"Open: {op.get('label', str(op.get('run_id', '?')))[:50]}", id={"type": "btn-recent-long", "index": i}, color="outline-primary", size="sm", className="me-2 mb-2")])
            for i, op in enumerate(recent_ops) if op.get("run_id")
        ] if recent_ops else [html.P("No recent categorical runs.", className="text-muted small")]
        return content, html.Div(recent_buttons), html.Div(), recent_ids
    sum_path = _categorical_summary_path(run_dir)
    if not sum_path:
        content = html.P("Current run is not a categorical batch. Run an analysis with 2+ slices (category values), or open a categorical run from the list below.", className="text-muted")
        recent_buttons = [
            html.Div([dbc.Button(f"Open: {op.get('label', str(op.get('run_id', '?')))[:50]}", id={"type": "btn-recent-long", "index": i}, color="outline-primary", size="sm", className="me-2 mb-2")])
            for i, op in enumerate(recent_ops) if op.get("run_id")
        ] if recent_ops else [html.P("No recent categorical runs.", className="text-muted small")]
        return content, html.Div(recent_buttons), html.Div(), recent_ids
    try:
        with open(sum_path, "r") as f:
            long_sum = json.load(f)
    except Exception:
        return html.P("Error reading categorical summary.", className="text-danger"), html.Div(), html.Div(), recent_ids
    years = long_sum.get("years") or []
    if not years:
        return html.P("No slices in this batch."), html.Div(), html.Div(), recent_ids
    rows = []
    for y in years:
        year = y.get("year", "?")
        subdir = _resolve_run_dir(y.get("run_dir", ""))
        terms_count = ""
        consistency = ""
        coverage = ""
        if subdir is not None and subdir.exists():
            sol_path = subdir / "solutions.json"
            res_path = subdir / "results.json"
            if sol_path.exists():
                try:
                    with open(sol_path, "r") as f:
                        sol = json.load(f)
                    par = sol.get("parsimonious") or {}
                    terms_list = par.get("terms") or []
                    terms_count = str(len(terms_list))
                    consistency = _fmt_num(par.get("overall_consistency"))
                    coverage = _fmt_num(par.get("overall_coverage"))
                except Exception:
                    pass
        rows.append({
            "Category value": year,
            "Parsimonious terms": terms_count,
            "Consistency": consistency,
            "Coverage": coverage,
            "run_dir": str(subdir),
        })
    content = html.Div([
        html.H5("Comparison across category values", className="mb-2"),
        html.P(f"Outcome: {long_sum.get('outcome', '')}; Conditions: {', '.join(long_sum.get('conditions', [])[:5])}{'…' if len(long_sum.get('conditions', [])) > 5 else ''}", className="text-muted small"),
    ])
    table = dash_table.DataTable(
        data=rows,
        columns=[{"name": c, "id": c} for c in ["Category value", "Parsimonious terms", "Consistency", "Coverage"]] + [{"name": "View", "id": "run_dir", "type": "text", "presentation": "markdown"}],
        page_action="none",
        style_cell={"textAlign": "left", "padding": "6px 8px"},
    )
    # Add "View results" links per row: use a custom column or separate div with buttons
    view_buttons = html.Div([
        dbc.Button(f"View {r['Category value']}", id={"type": "btn-long-view-year", "index": str(r["Category value"])}, color="outline-primary", size="sm", className="me-2 mb-2")
        for r in rows
    ])
    table_wrapper = html.Div([
        dash_table.DataTable(
            data=[{k: v for k, v in r.items() if k != "run_dir"} for r in rows],
            columns=[{"name": c, "id": c} for c in ["Category value", "Parsimonious terms", "Consistency", "Coverage"]],
            page_action="none",
            style_cell={"textAlign": "left", "padding": "6px 8px"},
        ),
        html.H6("View results by category value", className="mt-3 mb-2"),
        view_buttons,
    ])
    return content, table_wrapper, html.Div(), recent_ids


@app.callback(
    [Output('current-run-id', 'data', allow_duplicate=True), Output('url', 'pathname', allow_duplicate=True)],
    [Input({"type": "btn-recent-long", "index": ALL}, "n_clicks")],
    [State('categorical-recent-ids', 'data')],
    prevent_initial_call=True,
)
def categorical_open_recent(btn_clicks, recent_ids):
    """When user clicks a recent categorical run, set current-run-id and stay on categorical (table will update)."""
    ctx = callback_context
    if not ctx.triggered or not recent_ids:
        return dash.no_update, dash.no_update
    prop = ctx.triggered[0].get("prop_id", "")
    if "btn-recent-long" not in prop:
        return dash.no_update, dash.no_update
    try:
        id_part = prop.split(".n_clicks")[0]
        id_obj = json.loads(id_part.replace("'", '"'))
        i = id_obj.get("index", 0)
    except (json.JSONDecodeError, IndexError, KeyError):
        return dash.no_update, dash.no_update
    if isinstance(i, int) and 0 <= i < len(recent_ids):
        return recent_ids[i], "/categorical"
    return dash.no_update, dash.no_update


@app.callback(
    [Output('current-run-id', 'data', allow_duplicate=True), Output('url', 'pathname', allow_duplicate=True)],
    [Input({"type": "btn-long-view-year", "index": ALL}, "n_clicks")],
    [State('current-run-id', 'data')],
    prevent_initial_call=True,
)
def categorical_view_year(btn_clicks, current_run_id):
    """When user clicks View YEAR on categorical table, set current-run-id to that year's run and go to Results."""
    if not current_run_id:
        return dash.no_update, dash.no_update
    ctx = callback_context
    if not ctx.triggered:
        return dash.no_update, dash.no_update
    prop = ctx.triggered[0].get("prop_id", "")
    if "btn-long-view-year" not in prop:
        return dash.no_update, dash.no_update
    try:
        id_part = prop.split(".n_clicks")[0]
        id_obj = json.loads(id_part.replace("'", '"'))
        year = id_obj.get("index", "")
    except (json.JSONDecodeError, IndexError, KeyError):
        return dash.no_update, dash.no_update
    year_dir = Path(current_run_id) / f"run_{year}"
    if year_dir.exists():
        return str(year_dir), "/results"
    return dash.no_update, dash.no_update


# Default values for clearing analysis state when switching analysis type
_EMPTY_TOPography_SETTINGS = {"method": "weighted_euclidean", "label_col": None, "categorical": False, "label_col_by_year": {}, "view_mode": "single_year", "selected_year_index": 0}

@app.callback(
    [
        Output('analysis-mode', 'data'),
        Output('url', 'pathname'),
        Output('uploaded-files', 'data', allow_duplicate=True),
        Output('pending-categorical-files', 'data', allow_duplicate=True),
        Output('categorical-analysis-name', 'data', allow_duplicate=True),
        Output('model-spec', 'data', allow_duplicate=True),
        Output('tt-build-dir', 'data', allow_duplicate=True),
        Output('current-run-id', 'data', allow_duplicate=True),
        Output('step-output-visible', 'data', allow_duplicate=True),
        Output('topography-settings', 'data', allow_duplicate=True),
        Output('topography-details-by-year', 'data', allow_duplicate=True),
        Output('categorical-analytics-data', 'data', allow_duplicate=True),
        Output('descriptives-files-snapshot', 'data', allow_duplicate=True),
        Output('descriptives-page-files', 'data', allow_duplicate=True),
        Output('cross-sectional-files', 'data', allow_duplicate=True),
        Output('categorical-files-sealed', 'data', allow_duplicate=True),
        Output('desc-var-select', 'value'),
        Output('desc-plot-x', 'value'),
        Output('desc-plot-y', 'value'),
        Output('desc-plot-year', 'value'),
        Output('desc-stats-output', 'children', allow_duplicate=True),
        Output('desc-plot-output', 'children', allow_duplicate=True),
    ],
    [Input('btn-cross-sectional', 'n_clicks'), Input('btn-categorical', 'n_clicks')],
    prevent_initial_call=True,
)
def set_analysis_mode(btn_cross, btn_long):
    """When user selects Cross-sectional or Categorical, set mode, clear all prior analysis state, and go to Data."""
    ctx = callback_context
    no_up = (dash.no_update,) * 22
    if not ctx.triggered:
        return no_up
    trigger = ctx.triggered[0]
    value = trigger.get("value")
    if value is None or (isinstance(value, (int, float)) and value == 0):
        return no_up
    bid = trigger.get("prop_id", "").split(".")[0]
    clear_state = ([], [], '', None, None, None, None, _EMPTY_TOPography_SETTINGS, {}, None)
    clear_descriptives = (None, None, None, None, None, None, None, None, [], [])  # snapshot, page-files, cross-sectional-files, sealed, var, x, y, year, stats, plot
    no_up = (dash.no_update,) * 22
    if bid == "btn-cross-sectional":
        return "cross_sectional", "/data", *clear_state, *clear_descriptives
    if bid == "btn-categorical":
        return "categorical", "/data", *clear_state, *clear_descriptives
    return no_up


@app.callback(
    [
        Output('upload-status', 'children'),
        Output('data-preview', 'children'),
        Output('btn-data-next', 'disabled'),
        Output('uploaded-files', 'data', allow_duplicate=True),
        Output('cross-sectional-files', 'data'),
    ],
    [Input('upload-data', 'contents')],
    [State('upload-data', 'filename')],
    prevent_initial_call=True,
)
def handle_upload(contents, filename):
    """Save file to disk and update store. Single source of truth for cross-sectional upload - avoids dcc.Upload firing multiple times clearing data."""
    if contents is None or not contents:
        return dash.no_update, dash.no_update, dash.no_update, dash.no_update, dash.no_update
    # dcc.Upload with multiple=False can still pass list in some browsers
    if isinstance(contents, list):
        contents = contents[0] if contents else None
    if not contents or not isinstance(contents, str) or ',' not in contents:
        return dash.no_update, dash.no_update, dash.no_update, dash.no_update, dash.no_update
    fname = filename[0] if isinstance(filename, list) and filename else (filename or "")
    if not fname:
        return dash.no_update, dash.no_update, dash.no_update, dash.no_update, dash.no_update
    try:
        _, content_string = contents.split(',', 1)
        decoded = base64.b64decode(content_string)
        filepath = PROJECT_ROOT / "data" / fname
        with open(filepath, 'wb') as f:
            f.write(decoded)
        df = pd.read_csv(filepath)
        preview = html.Div([
            html.H5("Data Preview:"),
            html.P(f"Rows: {len(df)}, Columns: {len(df.columns)}"),
            dash_table.DataTable(data=df.head(10).to_dict('records'), columns=[{"name": i, "id": i} for i in df.columns], page_size=10)
        ])
        uploaded = [{"filename": fname, "path": str(filepath)}]
        return html.Div([html.P(f"✓ File uploaded: {fname}")], className="text-success"), preview, False, uploaded, uploaded
    except Exception as e:
        return html.Div([html.P(f"Error: {str(e)}")], className="text-danger"), "", True, dash.no_update, dash.no_update


@app.callback(
    Output('cross-sectional-remove-ui', 'children'),
    [Input('cross-sectional-files', 'data'), Input('url', 'pathname')],
    [State('analysis-mode', 'data')],
)
def show_remove_file_block(cross_sectional_files, pathname, analysis_mode):
    """Show Remove button when cross-sectional data page has one file. Uses cross-sectional-files (stable store)."""
    if pathname != '/data' or analysis_mode != 'cross_sectional' or not cross_sectional_files or len(cross_sectional_files) != 1:
        return []
    f = cross_sectional_files[0]
    name = f.get('filename', f.get('path', '?'))
    return html.Div([
        html.Span(f"File: {name} ", className="me-2"),
        dbc.Button("Remove", id="btn-remove-file-cross", color="outline-danger", size="sm"),
    ], className="d-flex align-items-center")


@app.callback(
    [
        Output('uploaded-files', 'data', allow_duplicate=True),
        Output('cross-sectional-files', 'data', allow_duplicate=True),
        Output('upload-status', 'children', allow_duplicate=True),
        Output('data-preview', 'children', allow_duplicate=True),
        Output('btn-data-next', 'disabled', allow_duplicate=True),
        Output('cross-sectional-remove-ui', 'children', allow_duplicate=True),
    ],
    [Input('btn-remove-file-cross', 'n_clicks')],
    prevent_initial_call=True,
)
def remove_cross_sectional_file(n_clicks):
    """Clear the uploaded file when Remove is clicked."""
    if not n_clicks:
        return dash.no_update, dash.no_update, dash.no_update, dash.no_update, dash.no_update, dash.no_update
    return [], None, "", "", True, []


# ---------- Categorical: multi-file upload, then enter year per file, then "Add files" ----------
def _parse_upload_content(c):
    """Extract base64 payload from 'data:...;base64,...' or return as-is. Handles various formats."""
    if c is None:
        return None
    s = c if isinstance(c, str) else str(c)
    s = s.strip()
    if not s:
        return None
    if "," in s:
        _, payload = s.split(",", 1)
        payload = payload.strip()
        return payload if payload else None
    return s


@app.callback(
    [Output('pending-categorical-files', 'data'), Output('data-preview-long', 'children')],
    [Input('upload-data-long', 'contents')],
    [State('upload-data-long', 'filename'), State('pending-categorical-files', 'data')],
    prevent_initial_call=True,
)
def handle_categorical_upload(contents, filename, pending):
    """Save all uploaded files to data/ and show list with year input per file. Supports single or multiple files."""
    if contents is None:
        return dash.no_update, dash.no_update
    # Normalize to flat lists (dcc.Upload may pass single values or nested structures depending on browser)
    if isinstance(contents, list):
        content_list = []
        for x in contents:
            if isinstance(x, list):
                content_list.extend(x)
            else:
                content_list.append(x)
    else:
        content_list = [contents]
    name_list = filename if isinstance(filename, list) else [filename]
    if not name_list or name_list == [None]:
        name_list = []
    name_list = [n or f"file_{i+1}.csv" for i, n in enumerate(name_list)]
    if len(name_list) < len(content_list):
        name_list = list(name_list) + [f"file_{i+1}.csv" for i in range(len(name_list), len(content_list))]
    saved = []
    errors = []
    data_dir = PROJECT_ROOT / "data"
    used_names = set()  # avoid overwriting when multiple files share the same name
    for i in range(len(content_list)):
        c = content_list[i]
        name = name_list[i] if i < len(name_list) else f"upload_{i+1}.csv"
        if not name:
            name = f"upload_{i+1}.csv"
        try:
            payload = _parse_upload_content(c)
            if not payload:
                continue
            decoded = base64.b64decode(payload)
            # Ensure unique filename to prevent overwrites (e.g. same-name files from different folders)
            base, ext = os.path.splitext(name)
            if not ext:
                ext = ".csv"
            unique_name = name
            counter = 1
            while unique_name in used_names or (data_dir / unique_name).exists():
                unique_name = f"{base}_{counter}{ext}"
                counter += 1
            used_names.add(unique_name)
            filepath = data_dir / unique_name
            with open(filepath, "wb") as f:
                f.write(decoded)
            saved.append({"filename": unique_name, "path": str(filepath)})
        except Exception as e:
            errors.append(f"{name}: {e}")
    if not saved:
        err_msg = html.Div([html.P("No files could be saved.", className="text-danger")] + [html.P(e, className="small") for e in errors]) if errors else html.P("Upload failed.", className="text-danger")
        return dash.no_update, err_msg
    pending_new = list(pending or []) + saved
    # Build list UI: show filenames; years input lives in categorical-data-outputs (always in layout for callback State)
    file_list = html.Ul([html.Li(f.get("filename", "?"), className="mb-1") for f in pending_new], className="mb-2")
    preview = html.Div([
        html.P(f"Saved {len(saved)} file(s). Enter year for each file (one per line, in order) in the section below, then click \"Add files\".", className="text-success mb-2"),
        html.H6("Files (in order):", className="mb-1"),
        file_list,
    ], className="border rounded p-3 bg-light")
    if errors:
        err_detail = f" ({len(saved)} of {len(content_list)} saved)" if len(content_list) > 1 else ""
        preview = html.Div([html.P("Some files failed" + err_detail + ": " + "; ".join(errors), className="text-warning small mb-2")] + [preview])
    return pending_new, preview


@app.callback(
    [
        Output('uploaded-files', 'data', allow_duplicate=True),
        Output('uploaded-files-list', 'children'),
        Output('btn-data-next-long', 'disabled'),
        Output('pending-categorical-files', 'data', allow_duplicate=True),
        Output('data-preview-long', 'children', allow_duplicate=True),
        Output('categorical-files-sealed', 'data'),
    ],
    [Input('btn-add-files', 'n_clicks')],
    [State('pending-categorical-files', 'data'), State('input-years-long', 'value'), State('uploaded-files', 'data')],
    prevent_initial_call=True,
)
def categorical_add_files(n_clicks, pending, years_text, existing_files):
    """Add all pending files with their entered years to the categorical list. Years from textarea (one per line)."""
    if not n_clicks or not pending:
        return dash.no_update, dash.no_update, dash.no_update, dash.no_update, dash.no_update, dash.no_update
    # Parse years from textarea: one per line, or comma-separated
    year_list = []
    if years_text:
        for line in str(years_text).replace(",", "\n").splitlines():
            v = line.strip()
            if v:
                try:
                    year_list.append(int(v))
                except (TypeError, ValueError):
                    year_list.append(None)
    while len(year_list) < len(pending):
        year_list.append(None)
    new_entries = []
    for i, f in enumerate(pending):
        y = year_list[i] if i < len(year_list) else None
        new_entries.append({"filename": f.get("filename", ""), "path": f.get("path", ""), "year": y})
    updated = list(existing_files or []) + new_entries
    list_items = [html.Div([html.Span(f"Year {f.get('year', '?')}: ", className="fw-bold"), f.get("filename", "?")], className="mb-1") for f in updated]
    list_ui = html.Div(list_items, className="border rounded p-2 bg-light") if list_items else html.P("No files added yet. Upload files, enter years, then click Add files.", className="text-muted small")
    next_disabled = len(updated) == 0
    preview = html.P("Files added. Upload more above if needed, or click Next below.", className="text-muted small")
    sealed = list(updated)  # sealed copy for descriptives/variables; never modified by Remove
    return updated, list_ui, next_disabled, [], preview, sealed


@app.callback(
    Output('categorical-analysis-name', 'data'),
    [Input('categorical-analysis-name-input', 'value')],
)
def store_categorical_analysis_name(value):
    """Persist optional analysis name from Data page for use when saving spec and recent ops."""
    return (value or "").strip() if value is not None else ""


@app.callback(
    [Output('uploaded-files-list', 'children', allow_duplicate=True), Output('btn-data-next-long', 'disabled', allow_duplicate=True)],
    [Input('uploaded-files', 'data')],
    prevent_initial_call=True,
)
def categorical_update_list(uploaded_files):
    """When uploaded-files changes, update list and Next button. For categorical we show year: filename with Remove button."""
    if not uploaded_files:
        return html.P("No files added yet. Upload files, enter years, then click Add files.", className="text-muted small"), True
    list_items = []
    for i, f in enumerate(uploaded_files):
        y = f.get("year", "?")
        name = f.get("filename", f.get("path", "?"))
        list_items.append(html.Div([
            html.Span(f"Year {y}: ", className="fw-bold"),
            name,
            dbc.Button("Remove", id={"type": "btn-remove-file-long", "index": i}, color="outline-danger", size="sm", className="ms-2"),
        ], className="mb-1 d-flex align-items-center"))
    list_ui = html.Div(list_items, className="border rounded p-2 bg-light")
    return list_ui, False


@app.callback(
    Output('uploaded-files', 'data', allow_duplicate=True),
    [Input({"type": "btn-remove-file-long", "index": ALL}, "n_clicks")],
    [State('uploaded-files', 'data'), State('url', 'pathname')],
    prevent_initial_call=True,
)
def remove_categorical_file(n_clicks_list, uploaded_files, pathname):
    """Remove a file from the categorical list when its Remove button is clicked. Only on /data to avoid spurious fires during navigation."""
    if pathname != '/data':
        return dash.no_update
    ctx = callback_context
    if not ctx.triggered or not uploaded_files:
        return dash.no_update
    trigger_id = getattr(ctx, "triggered_id", None)
    if isinstance(trigger_id, dict) and trigger_id.get("type") == "btn-remove-file-long":
        idx = trigger_id.get("index", -1)
    else:
        prop = (ctx.triggered[0] or {}).get("prop_id", "")
        if "btn-remove-file-long" not in prop:
            return dash.no_update
        try:
            id_part = prop.split(".", 1)[0]
            idx = int(json.loads(id_part.replace("'", '"'))["index"])
        except Exception:
            return dash.no_update
    if idx < 0 or idx >= len(uploaded_files):
        return dash.no_update
    updated = [f for i, f in enumerate(uploaded_files) if i != idx]
    return updated


@app.callback(
    [
        Output('dropdown-outcome', 'value', allow_duplicate=True),
        Output('dropdown-conditions', 'value', allow_duplicate=True),
        Output('check-negate-outcome', 'value', allow_duplicate=True),
    ],
    [Input('model-spec', 'data')],
    [State('url', 'pathname')],
    prevent_initial_call=True,
)
def restore_variables_from_spec(model_spec, pathname):
    """When resuming, pre-select outcome and conditions from loaded model_spec."""
    if pathname not in ('/data', '/variables') or not model_spec or not isinstance(model_spec, dict):
        return dash.no_update, dash.no_update, dash.no_update
    outcome = model_spec.get('outcome')
    conditions = model_spec.get('conditions')
    negate_outcome = ['negate'] if model_spec.get('negate_outcome') else []
    return outcome, conditions, negate_outcome


@app.callback(
    [Output('dropdown-outcome', 'options'), Output('dropdown-conditions', 'options'), Output('variables-column-notice', 'children')],
    [Input('uploaded-files', 'data'), Input('cross-sectional-files', 'data'), Input('categorical-files-sealed', 'data'), Input('url', 'pathname')],
    [State('analysis-mode', 'data')],
)
def update_column_dropdowns(uploaded_files, cross_sectional_files, sealed_files, pathname, analysis_mode):
    """Populate outcome and conditions dropdowns. For cross-sectional use cross-sectional-files (stable)."""
    files = uploaded_files or []
    if analysis_mode == "cross_sectional" and cross_sectional_files and len(cross_sectional_files) > 0:
        files = cross_sectional_files
    elif analysis_mode == "categorical" and sealed_files and len(sealed_files) > len(files):
        files = sealed_files
    if not files or len(files) == 0:
        return [], [], []
    try:
        if analysis_mode == "categorical" and len(files) > 1:
            # Ensure same variable names across all files: use intersection of columns
            all_cols = None
            for f in files:
                path = _resolve_data_path(f.get("path", f) if isinstance(f, dict) else f)
                if not path:
                    continue
                df = pd.read_csv(path, nrows=0)
                file_cols = set(df.columns)
                all_cols = file_cols if all_cols is None else (all_cols & file_cols)
            if not all_cols:
                notice = html.P("No variables are common to all files. Each file must contain the same column names for categorical analysis.", className="text-danger small mb-0")
                return [], [], notice
            cols = sorted(all_cols)
            notice = html.P(f"Only variables present in all {len(files)} files are listed so the same model applies to each year.", className="text-muted small mb-0")
        else:
            first = files[0]
            path = _resolve_data_path(first.get("path", first) if isinstance(first, dict) else first)
            if not path:
                return [], [], []
            df = pd.read_csv(path, nrows=0)
            cols = list(df.columns)
            notice = []
        opts = [{"label": c, "value": c} for c in cols]
        return opts, opts, notice
    except Exception:
        return [], [], []


@app.callback(
    Output('descriptives-files-snapshot', 'data'),
    [Input('url', 'pathname'), Input('uploaded-files', 'data'), Input('cross-sectional-files', 'data')],
    [State('analysis-mode', 'data')],
)
def snapshot_files_for_descriptives(pathname, uploaded_files, cross_sectional_files, analysis_mode):
    """Capture file list for descriptives. For cross-sectional use cross-sectional-files (stable); else uploaded-files."""
    if analysis_mode == 'cross_sectional' and cross_sectional_files and len(cross_sectional_files) > 0:
        return list(cross_sectional_files)
    if uploaded_files and len(uploaded_files) > 0:
        return list(uploaded_files)
    return dash.no_update


@app.callback(
    Output('descriptives-page-files', 'data'),
    [Input('url', 'pathname')],
    [State('uploaded-files', 'data'), State('descriptives-files-snapshot', 'data'), State('cross-sectional-files', 'data'), State('analysis-mode', 'data')],
)
def capture_files_for_descriptives_page(pathname, uploaded_files, snapshot_files, cross_sectional_files, analysis_mode):
    """When navigating to /descriptives, capture current file list. Prefer cross-sectional-files for cross-sectional."""
    if pathname != '/descriptives':
        return dash.no_update
    if analysis_mode == 'cross_sectional' and cross_sectional_files and len(cross_sectional_files) > 0:
        return list(cross_sectional_files)
    files = snapshot_files or uploaded_files or []
    return list(files) if files else None


def _get_descriptives_files(uploaded_files, snapshot_files, sealed_files, analysis_mode, page_files=None, cross_sectional_files=None):
    """Get best available file list. For cross-sectional prefer cross_sectional_files (stable store)."""
    files = []
    if analysis_mode == "cross_sectional" and cross_sectional_files and len(cross_sectional_files) > 0:
        files = cross_sectional_files
    if not files and page_files and len(page_files) > 0:
        files = page_files
    if not files:
        files = uploaded_files or []
    if analysis_mode == "categorical" and sealed_files and len(sealed_files) > len(files):
        files = sealed_files
    if snapshot_files and len(snapshot_files) > len(files):
        files = snapshot_files
    return files if files else []


@app.callback(
    Output('desc-var-select', 'options'),
    [Input('url', 'pathname'), Input('uploaded-files', 'data'), Input('descriptives-files-snapshot', 'data'), Input('descriptives-page-files', 'data'), Input('cross-sectional-files', 'data'), Input('analysis-mode', 'data')],
    [State('categorical-files-sealed', 'data')],
)
def update_desc_var_options(pathname, uploaded_files, snapshot_files, page_files, cross_sectional_files, analysis_mode, sealed_files):
    """Populate descriptives variable dropdown. Same pattern as Variables page - uses cross-sectional-files for cross-sectional."""
    files = _get_descriptives_files(uploaded_files, snapshot_files, sealed_files, analysis_mode, page_files, cross_sectional_files)
    if not files:
        return []
    try:
        if analysis_mode == "categorical" and len(files) > 1:
            all_cols = None
            for f in files:
                path = _resolve_data_path(f.get("path", f) if isinstance(f, dict) else f)
                if not path:
                    continue
                df = pd.read_csv(path, nrows=0)
                all_cols = set(df.columns) if all_cols is None else (all_cols & set(df.columns))
            cols = sorted(all_cols) if all_cols else []
        else:
            first = files[0]
            path = _resolve_data_path(first.get("path", first) if isinstance(first, dict) else first)
            if not path:
                return []
            df = pd.read_csv(path, nrows=0)
            cols = list(df.columns)
        return [{"label": c, "value": c} for c in cols]
    except Exception:
        return []


@app.callback(
    [
        Output('desc-plot-x', 'options'),
        Output('desc-plot-y', 'options'),
        Output('desc-plot-year', 'options'),
        Output('desc-plot-year-wrapper', 'style'),
    ],
    [Input('url', 'pathname'), Input('uploaded-files', 'data'), Input('descriptives-files-snapshot', 'data'), Input('descriptives-page-files', 'data'), Input('cross-sectional-files', 'data'), Input('analysis-mode', 'data')],
    [State('categorical-files-sealed', 'data')],
)
def update_descriptives_plot_dropdowns(pathname, uploaded_files, snapshot_files, page_files, cross_sectional_files, analysis_mode, sealed_files):
    """Populate plot X/Y/year dropdowns for descriptives."""
    files = _get_descriptives_files(uploaded_files, snapshot_files, sealed_files, analysis_mode, page_files, cross_sectional_files)
    if not files:
        return [], [], [], {'display': 'none'}
    try:
        if analysis_mode == "categorical" and len(files) > 1:
            all_cols = None
            for f in files:
                path = _resolve_data_path(f.get("path", f) if isinstance(f, dict) else f)
                if not path:
                    continue
                df = pd.read_csv(path, nrows=0)
                all_cols = set(df.columns) if all_cols is None else (all_cols & set(df.columns))
            cols = sorted(all_cols) if all_cols else []
            years = [f.get("year") for f in files if f.get("year") is not None and str(f.get("year")).strip() != ""]
            year_opts = [{"label": str(y), "value": y} for y in sorted(set(years))]
            year_style = {'display': 'inline-block'} if year_opts else {'display': 'none'}
        else:
            first = files[0]
            path = _resolve_data_path(first.get("path", first) if isinstance(first, dict) else first)
            if not path:
                return [], [], [], {'display': 'none'}
            df = pd.read_csv(path, nrows=0)
            cols = list(df.columns)
            year_opts = []
            year_style = {'display': 'none'}
        opts = [{"label": c, "value": c} for c in cols]
        return opts, opts, year_opts, year_style
    except Exception:
        return [], [], [], {'display': 'none'}


@app.callback(
    Output('desc-stats-output', 'children', allow_duplicate=True),
    [Input('btn-generate-desc-stats', 'n_clicks')],
    [State('desc-var-select', 'value'), State('uploaded-files', 'data'), State('cross-sectional-files', 'data'), State('descriptives-files-snapshot', 'data'), State('categorical-files-sealed', 'data'), State('analysis-mode', 'data')],
    prevent_initial_call=True,
)
def generate_descriptive_stats(n_clicks, selected_vars, uploaded_files, cross_sectional_files, snapshot_files, sealed_files, analysis_mode):
    """Generate descriptive stats. Cross-sectional: use cross-sectional-files (stable). Categorical: use sealed."""
    if analysis_mode == "categorical":
        u, s, sealed = (uploaded_files or []), (snapshot_files or []), (sealed_files or [])
        files_to_use = max([u, s, sealed], key=len) if (u or s or sealed) else []
    else:
        files_to_use = cross_sectional_files or uploaded_files
    if not n_clicks or not selected_vars or not files_to_use:
        return html.Div()
    # Ensure selected_vars is a list (dropdown can return str when single selection)
    var_list = selected_vars if isinstance(selected_vars, list) else [selected_vars] if selected_vars else []
    if not var_list:
        return html.Div()
    try:
        if analysis_mode == "categorical" and len(files_to_use) > 1:
            # Sort by year (old to new); files without year go last
            def _year_sort_key(f):
                y = f.get("year")
                if y is None or (isinstance(y, str) and str(y).strip() == ""):
                    return (1, float("inf"))  # no year → last
                try:
                    return (0, int(y))
                except (TypeError, ValueError):
                    return (0, y)
            sorted_files = sorted(files_to_use, key=_year_sort_key)
            tables = []
            for f in sorted_files:
                path = f.get("path", f) if isinstance(f, dict) else f
                year = f.get("year", "?")
                try:
                    df = pd.read_csv(path)
                    subset = df[[c for c in var_list if c in df.columns]]
                    if subset.empty:
                        tables.append(html.Div([
                            html.H6(f"Year {year}", className="mt-3 mb-2"),
                            html.P(f"Selected variables not found in this file. File columns may differ from other years.", className="text-warning small"),
                        ]))
                        continue
                    desc = subset.describe(include='all').round(4)
                    desc = desc.reset_index()
                    tbl = dash_table.DataTable(
                        data=desc.to_dict('records'),
                        columns=[{"name": i, "id": i} for i in desc.columns],
                        page_size=20,
                        style_table={"overflowX": "auto"},
                        style_cell={"textAlign": "left", "padding": "8px"},
                    )
                    tables.append(html.Div([
                        html.H6(f"Year {year}", className="mt-3 mb-2"),
                        tbl,
                    ]))
                except Exception as e:
                    tables.append(html.Div([
                        html.H6(f"Year {year}", className="mt-3 mb-2"),
                        html.P(f"Error reading file: {e}", className="text-danger small"),
                    ]))
            return html.Div(tables, className="border rounded p-3 bg-light") if tables else html.Div()
        else:
            first = files_to_use[0]
            path = first.get("path", first) if isinstance(first, dict) else first
            df = pd.read_csv(path)
            subset = df[[c for c in var_list if c in df.columns]]
            if subset.empty:
                return html.P("No valid variables selected.", className="text-muted")
            desc = subset.describe(include='all').round(4)
            desc = desc.reset_index()
            return html.Div([
                dash_table.DataTable(
                    data=desc.to_dict('records'),
                    columns=[{"name": i, "id": i} for i in desc.columns],
                    page_size=20,
                    style_table={"overflowX": "auto"},
                    style_cell={"textAlign": "left", "padding": "8px"},
                )
            ], className="border rounded p-3 bg-light")
    except Exception as e:
        return html.P(f"Error generating stats: {e}", className="text-danger")


@app.callback(
    Output('desc-plot-output', 'children', allow_duplicate=True),
    [Input('btn-generate-desc-plot', 'n_clicks')],
    [
        State('desc-plot-x', 'value'),
        State('desc-plot-y', 'value'),
        State('desc-plot-year', 'value'),
        State('uploaded-files', 'data'),
        State('cross-sectional-files', 'data'),
        State('analysis-mode', 'data'),
    ],
    prevent_initial_call=True,
)
def generate_desc_plot(n_clicks, x_var, y_var, year_val, uploaded_files, cross_sectional_files, analysis_mode):
    """Generate X/Y scatter plot. Cross-sectional: use cross-sectional-files. Categorical: use uploaded_files."""
    files = cross_sectional_files if analysis_mode == "cross_sectional" else uploaded_files
    if not n_clicks or not x_var or not y_var or not files or not HAS_PLOTLY:
        if not HAS_PLOTLY:
            return html.P("Plotly is not installed. Install with: pip install plotly", className="text-muted")
        return html.Div()
    try:
        if analysis_mode == "categorical" and len(files) > 1:
            target = None
            for f in files:
                if f.get("year") == year_val:
                    target = f
                    break
            if target is None:
                target = files[0]
            path = target.get("path", target) if isinstance(target, dict) else target
        else:
            first = files[0]
            path = first.get("path", first) if isinstance(first, dict) else first
        df = pd.read_csv(path)
        if x_var not in df.columns or y_var not in df.columns:
            return html.P("Selected variables not found in data.", className="text-danger")
        fig = go.Figure(data=[go.Scatter(x=df[x_var], y=df[y_var], mode='markers', name='')])
        fig.update_layout(title=f"{y_var} vs {x_var}", xaxis_title=x_var, yaxis_title=y_var)
        fig.update_layout(margin=dict(l=60, r=40, t=50, b=50))
        return dcc.Graph(figure=fig, config={"displayModeBar": True, "responsive": True})
    except Exception as e:
        return html.P(f"Error generating plot: {e}", className="text-danger")


@app.callback(Output('url', 'pathname', allow_duplicate=True), Input('btn-data-next', 'n_clicks'), prevent_initial_call=True)
def navigate_data_next_cross(btn_clicks):
    """Only navigate when user actually clicks Next; ignore initial render (n_clicks=0) so Data page stays."""
    if btn_clicks is None or (isinstance(btn_clicks, (int, float)) and btn_clicks == 0):
        return dash.no_update
    return '/descriptives'


@app.callback(Output('url', 'pathname', allow_duplicate=True), Input('btn-data-next-long', 'n_clicks'), prevent_initial_call=True)
def navigate_data_next_long(btn_clicks):
    """Only navigate when user actually clicks Next; ignore initial render (n_clicks=0) so Data page stays."""
    if btn_clicks is None or (isinstance(btn_clicks, (int, float)) and btn_clicks == 0):
        return dash.no_update
    return '/descriptives'


@app.callback(Output('url', 'pathname', allow_duplicate=True), Input('btn-descriptives-next', 'n_clicks'), prevent_initial_call=True)
def navigate_descriptives_next(btn_clicks):
    """From Descriptives step, go to Variables."""
    if btn_clicks is None or (isinstance(btn_clicks, (int, float)) and btn_clicks == 0):
        return dash.no_update
    return '/variables'


@app.callback(
    [Output('model-spec', 'data'), Output('url', 'pathname', allow_duplicate=True)],
    [Input('btn-variables-next', 'n_clicks')],
    [State('uploaded-files', 'data'), State('cross-sectional-files', 'data'), State('categorical-files-sealed', 'data'), State('dropdown-outcome', 'value'), State('dropdown-conditions', 'value'),
     State('check-negate-outcome', 'value'), State('analysis-mode', 'data'),
     State('categorical-analysis-name', 'data')],
    prevent_initial_call=True
)
def variables_next_save_spec(n_clicks, uploaded_files, cross_sectional_files, sealed_files, outcome, conditions, negate_outcome, analysis_mode, categorical_analysis_name):
    if n_clicks is None or (isinstance(n_clicks, (int, float)) and n_clicks == 0):
        return dash.no_update, dash.no_update
    if analysis_mode == "cross_sectional" and cross_sectional_files and len(cross_sectional_files) > 0:
        files = cross_sectional_files
    elif analysis_mode == "categorical" and sealed_files and len(sealed_files) >= len(uploaded_files or []):
        files = sealed_files
    else:
        files = uploaded_files
    if not files or not outcome or not conditions:
        return None, dash.no_update
    first = files[0]
    dataset_path = first.get("path", first) if isinstance(first, dict) else first
    negate_list = negate_outcome if isinstance(negate_outcome, list) else []
    spec = {
        "dataset": dataset_path,
        "outcome": outcome,
        "conditions": conditions,
        "negated": [],
        "negate_outcome": "negate" in negate_list,
        "truth_table": {"incl_cut": 0, "n_cut": 0, "pri_cut": 0, "include_remainders": True},
        "solution_type": "all",
        "calibration": {"enabled": False, "method": None, "thresholds": {}},
    }
    if analysis_mode == "categorical" and len(files) > 0:
        spec["categorical_datasets"] = [
            {"year": f.get("year"), "path": f.get("path", f.get("filename", "")), "filename": f.get("filename", "")}
            for f in files
        ]
        if categorical_analysis_name and str(categorical_analysis_name).strip():
            spec["categorical_analysis_name"] = str(categorical_analysis_name).strip()
    return spec, '/truth-table'


def _do_build_truth_table(model_spec):
    """Run R to build truth table; returns (status_html, table_html, run_dir_str or None).
    For categorical (2+ datasets), builds one truth table per year and returns them in expand/collapse sections."""
    if not model_spec:
        return "", "", None
    rscript = find_rscript()
    if not rscript:
        return html.Div([html.P("R was not found. Install R and add to PATH.", className="text-danger")]), "", None
    ok, pack_err = check_r_packages(rscript)
    if not ok:
        return pack_err, "", None

    categorical = _spec_categorical_datasets(model_spec)
    if len(categorical) >= 2:
        return _do_build_truth_tables_categorical(model_spec, categorical, rscript)

    timestamp = datetime.now().strftime("%Y_%m_%d_%H%M")
    run_dir = PROJECT_ROOT / "runs" / f"tt_build_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    spec_path = run_dir / "spec.json"
    spec = dict(model_spec)
    spec.pop("categorical_datasets", None)
    spec["truth_table"] = {"incl_cut": 0, "n_cut": 0, "pri_cut": 0, "include_remainders": True}
    spec["dataset"] = _dataset_path_for_spec(spec.get("dataset", ""))
    save_spec(spec, str(spec_path))
    try:
        result = subprocess.run(
            [rscript, "engine/build_truth_table.R", str(spec_path)],
            capture_output=True, text=True, cwd=str(PROJECT_ROOT), env=_rscript_env(rscript)
        )
        if result.returncode != 0:
            friendly = _r_error_friendly_message(result.stderr or "", result.stdout or "")
            if friendly is not None:
                return (friendly, "", None)
            return (html.Div([html.P("Truth table build failed", className="text-danger"), html.Pre(result.stderr or result.stdout or "No output", className="bg-light p-3")]), "", None)
        tt_path = run_dir / "truth_table.csv"
        if not tt_path.exists():
            return html.P("Truth table file was not created.", className="text-warning"), "", None
        df = pd.read_csv(tt_path)
        df.insert(0, "Index", range(1, len(df) + 1))
        n_rows = len(df)
        status = html.Div([html.P(f"✓ Truth table built: {n_rows} configurations", className="text-success")])
        table = dash_table.DataTable(
            data=df.to_dict("records"),
            columns=[{"name": i, "id": i} for i in df.columns],
            page_action="none",
            virtualization=False,
            style_table={"overflowX": "auto"},
            style_cell={"textAlign": "left", "padding": "6px 8px"},
        )
        return status, html.Div([html.H5("Truth table (raw consistency, n, PRI, etc.)", className="mb-2"), table]), _run_dir_to_store(run_dir)
    except Exception as e:
        return html.Div([html.P(f"Error: {str(e)}", className="text-danger")]), "", None


def _do_build_truth_tables_categorical(model_spec, categorical_datasets, rscript):
    """Build one truth table per year; return (status_html, accordion_html, parent_dir)."""
    timestamp = datetime.now().strftime("%Y_%m_%d_%H%M")
    parent_dir = PROJECT_ROOT / "runs" / f"tt_build_{timestamp}_multi"
    parent_dir.mkdir(parents=True, exist_ok=True)
    status_parts = []
    accordion_parts = []
    errors = []
    for entry in categorical_datasets:
        year = entry.get("year", "?")
        path = entry.get("path", "")
        if path and not Path(path).exists():
            path = str(PROJECT_ROOT / path)
        if not path or not Path(path).exists():
            errors.append(f"Year {year}: file not found")
            continue
        subdir = parent_dir / f"run_{year}"
        subdir.mkdir(parents=True, exist_ok=True)
        spec_one = {k: v for k, v in model_spec.items() if k != "categorical_datasets"}
        spec_one["dataset"] = _dataset_path_for_spec(path)
        spec_one["year"] = year
        spec_one["truth_table"] = {"incl_cut": 0, "n_cut": 0, "pri_cut": 0, "include_remainders": True}
        spec_path = subdir / "spec.json"
        save_spec(spec_one, str(spec_path))
        try:
            result = subprocess.run(
                [rscript, "engine/build_truth_table.R", str(spec_path)],
                capture_output=True, text=True, cwd=str(PROJECT_ROOT), env=_rscript_env(rscript),
            )
            if result.returncode != 0:
                errors.append(f"Year {year}: R failed")
                friendly = _r_error_friendly_message(result.stderr or "", result.stdout or "")
                err_content = friendly if friendly is not None else html.Pre(result.stderr or result.stdout or "No output", className="bg-light p-2 small mt-2")
                accordion_parts.append(
                    html.Details([
                        html.Summary(f"Year {year} — build failed", style={"cursor": "pointer", "fontWeight": "bold"}),
                        err_content,
                    ], className="border rounded p-2 mb-2")
                )
                continue
            tt_path = subdir / "truth_table.csv"
            if not tt_path.exists():
                errors.append(f"Year {year}: no truth_table.csv")
                accordion_parts.append(
                    html.Details([
                        html.Summary(f"Year {year} — no table file", style={"cursor": "pointer", "fontWeight": "bold"}),
                    ], className="border rounded p-2 mb-2")
                )
                continue
            df = pd.read_csv(tt_path)
            df.insert(0, "Index", range(1, len(df) + 1))
            n_rows = len(df)
            status_parts.append(f"Year {year}: {n_rows} configurations")
            tbl = dash_table.DataTable(
                data=df.to_dict("records"),
                columns=[{"name": i, "id": i} for i in df.columns],
                page_action="none",
                virtualization=False,
                style_table={"overflowX": "auto"},
                style_cell={"textAlign": "left", "padding": "6px 8px"},
            )
            accordion_parts.append(
                html.Details([
                    html.Summary(f"Year {year} — {n_rows} configurations (click to expand)", style={"cursor": "pointer", "fontWeight": "bold"}),
                    html.Div(tbl, className="mt-2"),
                ], className="border rounded p-2 mb-2", open=False)
            )
        except Exception as e:
            errors.append(f"Year {year}: {e}")
            accordion_parts.append(
                html.Details([
                    html.Summary(f"Year {year} — error", style={"cursor": "pointer", "fontWeight": "bold"}),
                    html.P(str(e), className="text-danger small mt-2"),
                ], className="border rounded p-2 mb-2")
            )
    if not status_parts:
        status = html.Div([html.P("No truth tables could be built.", className="text-danger"), html.P("; ".join(errors), className="small")])
        return status, html.Div(accordion_parts) if accordion_parts else html.Div(), _run_dir_to_store(parent_dir)
    status = html.Div([
        html.P(f"✓ Truth tables built for {len(status_parts)} year(s). Click each year to expand.", className="text-success"),
        html.Ul([html.Li(s) for s in status_parts], className="mb-0 small"),
    ])
    table_ui = html.Div([
        html.H5("Truth tables by year (raw consistency, n, PRI, etc.)", className="mb-3"),
        html.Div(accordion_parts),
    ])
    if errors:
        status = html.Div([status, html.P("Warnings: " + "; ".join(errors), className="text-warning small mt-2")])
    return status, table_ui, _run_dir_to_store(parent_dir)


@app.callback(
    [Output('tt-status', 'children'), Output('tt-table', 'children'), Output('tt-build-dir', 'data'), Output('tt-loading', 'children')],
    [Input('url', 'pathname'), Input('model-spec', 'data')],
)
def build_truth_table(pathname, model_spec):
    """Build truth table when user lands on Truth table page or when model-spec changes (e.g. after editing Variables).
    Rebuilds with current spec so changing variables and clicking Next always produces a fresh truth table."""
    if pathname != '/truth-table':
        return dash.no_update, dash.no_update, dash.no_update, dash.no_update
    if not model_spec:
        msg = html.Div([
            html.P("No model specification yet. Complete step 2 (Variables): select outcome and conditions, then click Next.", className="text-warning"),
            dcc.Link("Go to Variables →", href="/variables"),
        ])
        return msg, "", None, []
    status, table, build_dir = _do_build_truth_table(model_spec)
    return status, table, build_dir, []


@app.callback(
    [Output('input-nec-cons', 'value'), Output('input-nec-cov', 'value')],
    [Input('url', 'pathname'), Input('model-spec', 'data')],
)
def restore_necessity_thresholds(pathname, model_spec):
    """When on Parameters page, restore necessity thresholds from model_spec (e.g. after resume)."""
    if pathname != '/parameters' or not model_spec or not isinstance(model_spec, dict):
        return dash.no_update, dash.no_update
    nec_cons = model_spec.get('nec_cons_threshold')
    nec_cov = model_spec.get('nec_cov_threshold')
    try:
        cons = float(nec_cons) if nec_cons is not None else 0.90
    except (TypeError, ValueError):
        cons = 0.90
    try:
        cov = float(nec_cov) if nec_cov is not None else 0.10
    except (TypeError, ValueError):
        cov = 0.10
    return cons, cov


@app.callback(Output('url', 'pathname', allow_duplicate=True), Input('btn-tt-next', 'n_clicks'), prevent_initial_call=True)
def navigate_tt_to_parameters(btn_clicks):
    """Only navigate when user actually clicked the button; avoid firing when component mounts on truth-table page."""
    ctx = dash.callback_context
    if not ctx.triggered or not btn_clicks:
        return dash.no_update
    prop = (ctx.triggered[0] or {}).get("prop_id") or ""
    if "btn-tt-next" not in prop:
        return dash.no_update
    return "/parameters"


@app.callback(
    [Output('model-spec', 'data', allow_duplicate=True), Output('url', 'pathname', allow_duplicate=True)],
    [Input('btn-parameters-next', 'n_clicks')],
    [State('model-spec', 'data'), State('slider-incl-cut', 'value'), State('slider-n-cut', 'value'),
     State('slider-pri-cut', 'value'), State('check-remainders', 'value'), State('radio-solution-type', 'value'),
     State('input-nec-cons', 'value'), State('input-nec-cov', 'value')],
    prevent_initial_call=True
)
def parameters_next_save_spec(n_clicks, model_spec, incl_cut, n_cut, pri_cut, remainders, solution_type, nec_cons, nec_cov):
    if n_clicks is None:
        return dash.no_update, dash.no_update
    if not model_spec:
        return dash.no_update, '/run'
    spec = dict(model_spec)
    spec["truth_table"] = {
        "incl_cut": incl_cut if incl_cut is not None else 0.8,
        "n_cut": int(n_cut) if n_cut is not None else 1,
        "pri_cut": pri_cut if pri_cut is not None else 0,
        "include_remainders": bool(remainders and "include" in (remainders if isinstance(remainders, list) else [])),
    }
    spec["solution_type"] = solution_type or "all"
    try:
        spec["nec_cons_threshold"] = float(nec_cons) if nec_cons is not None else 0.90
    except (TypeError, ValueError):
        spec["nec_cons_threshold"] = 0.90
    try:
        spec["nec_cov_threshold"] = float(nec_cov) if nec_cov is not None else 0.10
    except (TypeError, ValueError):
        spec["nec_cov_threshold"] = 0.10
    return spec, '/run'


def _do_run_analysis(spec):
    """Run QCA analysis; returns (status_html, progress_html, link_html, run_dir_str or None).
    If spec has categorical_datasets with 2+ entries, runs one analysis per year and returns parent run dir."""
    if spec is None:
        return (
            html.Div([
                html.P("No model specification. Please complete steps 1–4: go to Parameters and click 'Next: Run analysis'.", className="text-warning"),
                dcc.Link("← Back to Parameters", href="/parameters"),
            ]),
            "", "", None
        )
    categorical = _spec_categorical_datasets(spec)
    if len(categorical) >= 2:
        return _do_run_categorical(spec, categorical)
    timestamp = datetime.now().strftime("%Y_%m_%d_%H%M")
    run_dir = PROJECT_ROOT / "runs" / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    spec_path = run_dir / "spec.json"
    save_spec(spec, str(spec_path))
    spec_for_r = spec.copy()
    spec_for_r.pop("categorical_datasets", None)
    ds = spec_for_r.get("dataset", "")
    spec_for_r["dataset"] = _dataset_path_for_spec(ds)
    save_spec(spec_for_r, str(spec_path))
    rscript = find_rscript()
    if not rscript:
        return html.Div([
            html.P("✗ R was not found.", className="text-danger"),
            html.P("Install R from https://cran.r-project.org/ and add R to your system PATH, or install R in the default location (e.g. C:\\Program Files\\R\\R-4.x.x\\bin)."),
        ]), "", "", None
    ok, pack_err = check_r_packages(rscript)
    if not ok:
        return pack_err, "", "", None

    try:
        cmd = [rscript, "engine/run_qca.R", str(spec_path)]
        result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(PROJECT_ROOT), env=_rscript_env(rscript))
        if result.returncode == 0:
            status = html.Div([html.P("✓ Analysis completed successfully!", className="text-success")])
            run_dir_stored = _run_dir_to_store(run_dir)
            progress = html.Div([html.P("Results saved to:", className="mb-2"), html.Code(run_dir_stored or str(run_dir), className="bg-light p-2")])
            link = html.Div([dcc.Link(dbc.Button("View Results", color="primary", className="mt-3"), href="/results")])
            return status, progress, link, run_dir_stored
        friendly = _r_error_friendly_message(result.stderr or "", result.stdout or "")
        if friendly is not None:
            return friendly, "", "", None
        error_msg = html.Div([html.P("✗ Analysis failed", className="text-danger"), html.Pre(result.stderr or result.stdout or "No output", className="bg-light p-3")])
        return error_msg, "", "", None
    except Exception as e:
        return html.Div([html.P(f"✗ Error: {str(e)}", className="text-danger")]), "", "", None


def _do_run_categorical(spec, categorical_datasets):
    """Run one QCA per category slice; create parent run dir with subdirs run_<value>; write categorical_summary.json. Returns (status, progress, link, parent_run_dir)."""
    rscript = find_rscript()
    if not rscript:
        return html.Div([
            html.P("✗ R was not found.", className="text-danger"),
            html.P("Install R and add to PATH."),
        ]), "", "", None
    ok, pack_err = check_r_packages(rscript)
    if not ok:
        return pack_err, "", "", None
    timestamp = datetime.now().strftime("%Y_%m_%d_%H%M")
    parent_dir = PROJECT_ROOT / "runs" / f"run_{timestamp}_multi"
    parent_dir.mkdir(parents=True, exist_ok=True)
    years_done = []
    errors = []
    for entry in categorical_datasets:
        year = entry.get("year", "?")
        path = entry.get("path", "")
        if path and not Path(path).exists():
            path = str(PROJECT_ROOT / path)
        if not path or not Path(path).exists():
            errors.append(f"Year {year}: file not found")
            continue
        subdir = parent_dir / f"run_{year}"
        subdir.mkdir(parents=True, exist_ok=True)
        spec_one = {k: v for k, v in spec.items() if k != "categorical_datasets"}
        spec_one["dataset"] = _dataset_path_for_spec(path)
        spec_one["year"] = year
        spec_path = subdir / "spec.json"
        save_spec(spec_one, str(spec_path))
        try:
            result = subprocess.run(
                [rscript, "engine/run_qca.R", str(spec_path)],
                capture_output=True, text=True, cwd=str(PROJECT_ROOT), env=_rscript_env(rscript),
            )
            if result.returncode == 0:
                years_done.append({"year": year, "run_dir": _run_dir_to_store(subdir)})
            else:
                errors.append(f"Year {year}: R failed")
        except Exception as e:
            errors.append(f"Year {year}: {e}")
    summary_data = {
        "categorical": True,
        "years": years_done,
        "errors": errors,
        "outcome": spec.get("outcome", ""),
        "conditions": spec.get("conditions", []),
    }
    can = _spec_categorical_analysis_name(spec)
    if can:
        summary_data["categorical_analysis_name"] = can
        summary_data["longitudinal_analysis_name"] = can  # legacy readers / older exports
    with open(parent_dir / CATEGORICAL_SUMMARY_JSON, "w") as f:
        json.dump(summary_data, f, indent=2)
    if years_done:
        status = html.Div([html.P(f"✓ Categorical analysis: {len(years_done)} slice(s) completed.", className="text-success")])
        if errors:
            status = html.Div([status, html.P("Warnings: " + "; ".join(errors), className="text-warning small")])
        parent_stored = _run_dir_to_store(parent_dir)
        progress = html.Div([html.P("Results saved to:", className="mb-2"), html.Code(parent_stored or str(parent_dir), className="bg-light p-2")])
        link = html.Div([dcc.Link(dbc.Button("View results", color="primary", className="mt-3"), href="/results")])
        return status, progress, link, parent_stored
    error_msg = html.Div([html.P("✗ No year completed.", className="text-danger"), html.P("; ".join(errors), className="small")])
    return error_msg, "", "", None


@app.callback(
    [Output('run-status', 'children'), Output('run-progress', 'children'), Output('run-results-link', 'children'), Output('current-run-id', 'data'), Output('run-loading', 'children')],
    [Input('url', 'pathname'), Input('btn-run', 'n_clicks')],
    [State('model-spec', 'data'), State('analysis-mode', 'data')],
)
def run_analysis(pathname, n_clicks, spec, analysis_mode):
    """Run analysis when user lands on Run page or clicks Execute analysis."""
    ctx = dash.callback_context
    triggered = (ctx.triggered or [{}])[0].get('prop_id') or ''
    on_run_page = pathname == '/run'
    button_clicked = 'btn-run' in triggered
    if not on_run_page and not button_clicked:
        return dash.no_update, dash.no_update, dash.no_update, dash.no_update, dash.no_update
    if not spec:
        msg = html.Div([html.P("No model specification. Complete steps 1–4 and click Next on Parameters.", className="text-warning"), dcc.Link("← Parameters", href="/parameters")])
        return msg, "", "", None, []
    status, progress, link, run_dir = _do_run_analysis(spec)
    if run_dir:
        if analysis_mode == "categorical":
            long_ds = _spec_categorical_datasets(spec)
            filenames = [e.get("filename", "") for e in long_ds if e.get("filename")]
            save_recent_operation(
                run_dir,
                spec.get("outcome", ""),
                spec.get("conditions", []),
                "",  # dataset_name built below for categorical
                mode=analysis_mode,
                analysis_name=spec.get("categorical_analysis_name"),
                categorical_filenames=filenames if filenames else None,
            )
        else:
            save_recent_operation(
                run_dir,
                spec.get("outcome", ""),
                spec.get("conditions", []),
                Path(spec.get("dataset", "")).name,
                mode=analysis_mode,
            )
    return status, progress, link, run_dir, []


@app.callback(
    Output('current-run-id', 'data', allow_duplicate=True),
    [Input({"type": "btn-load-year", "index": ALL}, "n_clicks")],
    [State("current-run-id", "data")],
    prevent_initial_call=True,
)
def results_load_year(btn_clicks, current_run_id):
    """When user clicks 'Load YEAR' on categorical batch results, set current-run-id to that year's run dir."""
    if not current_run_id:
        return dash.no_update
    ctx = callback_context
    if not ctx.triggered:
        return dash.no_update
    prop = ctx.triggered[0].get("prop_id", "")
    if "btn-load-year" not in prop or ".n_clicks" not in prop:
        return dash.no_update
    try:
        # prop_id is like '{"type":"btn-load-year","index":"2018"}.n_clicks'
        id_part = prop.split(".n_clicks")[0]
        id_obj = json.loads(id_part.replace("'", '"'))
        year = id_obj.get("index", "")
    except (json.JSONDecodeError, IndexError, KeyError):
        return dash.no_update
    if not year:
        return dash.no_update
    year_dir = Path(current_run_id) / f"run_{year}"
    if year_dir.exists():
        return str(year_dir)
    return dash.no_update


def _render_model_tested_block(run_dir):
    """Return Dash components for the 'Model tested' disclosure block (outcome, conditions, negate)."""
    model = _model_tested_from_run(run_dir)
    if not model:
        return html.Div()
    outcome = model.get("outcome", "") or "—"
    conditions = model.get("conditions") or []
    negate = model.get("negate_outcome", False)
    outcome_label = f"~{outcome}" if negate else outcome
    children = [
        html.H4("Model tested", className="mb-2"),
        html.P([html.Strong("Outcome: "), outcome_label], className="mb-1"),
        html.P([html.Strong("Conditions: "), ", ".join(conditions) if conditions else "—"], className="mb-0"),
    ]
    if model.get("years"):
        name = model.get("categorical_name", "")
        years = model["years"]
        children.append(html.P([html.Strong("Categorical: "), name or f"{len(years)} slice(s)", " — ", ", ".join(str(y.get("year", "?")) for y in years)], className="text-muted small mt-1 mb-0"))
    return html.Div(children, className="border rounded p-3 bg-light mb-4")


@app.callback(Output('results-content', 'children'), [Input('url', 'pathname'), Input('btn-load-results', 'n_clicks'), Input('current-run-id', 'data')])
def display_results(pathname, _n_clicks, run_id):
    if pathname not in ("/results", "/categorical"):
        return dash.no_update
    if not run_id:
        return html.P("No results available. Run an analysis from step 5 first.", className="text-warning")
    run_dir = _resolve_run_dir(run_id)
    if run_dir is None:
        return html.P("Run directory not found. Re-run analysis or open a recent run.", className="text-warning")
    sum_path = _categorical_summary_path(run_dir)
    model_block = _render_model_tested_block(run_dir)
    if sum_path:
        try:
            with open(sum_path, "r") as f:
                long_sum = json.load(f)
        except Exception:
            long_sum = {}
        years = long_sum.get("years") or []
        if years:
            return html.Div([
                model_block,
                html.H4("Categorical results"),
                html.P(f"{len(years)} slice(s) analyzed. Below: aggregate table (which configurations appear for which category values) and expandable per-slice results.", className="text-muted mb-0"),
            ])
    results_path = run_dir / "results.json"
    if not results_path.exists():
        return html.Div([model_block, html.P("Results file not found.")])
    with open(results_path, 'r') as f:
        results = json.load(f)
    if not results.get('success'):
        return html.Div([model_block, html.P("Analysis failed", className="text-danger"), html.P(results.get('error', 'Unknown error'))])
    summary = results.get('summary') or {}
    if not isinstance(summary, dict):
        summary = {}
    oc = summary.get('overall_consistency')
    ov = summary.get('overall_coverage')
    if (oc is None or ov is None) and (run_dir / "solutions.json").exists():
        try:
            with open(run_dir / "solutions.json", 'r') as f:
                sol = json.load(f)
            par = sol.get("parsimonious") or {}
            if oc is None:
                oc = par.get("overall_consistency")
            if ov is None:
                ov = par.get("overall_coverage")
        except Exception:
            pass
    # Cross-sectional: Summary plus full fsQCA-style tables (Complex, Parsimonious, Intermediate, Sections A–D, truth table, validation)
    tables = _render_single_run_tables(run_dir)
    return html.Div([
        model_block,
        html.H4("Summary"),
        html.Ul([
            html.Li(f"Parsimonious Configurations: {summary.get('parsimonious_terms', 'N/A')}"),
            html.Li(f"Overall Consistency: {_fmt_num(oc)}"),
            html.Li(f"Overall Coverage: {_fmt_num(ov)}")
        ], className="mb-4"),
        html.Div(tables),
    ])


def _model_tested_from_run(run_dir):
    """Read outcome, conditions, negate_outcome (and optional categorical info) from run directory. Returns dict or None."""
    run_dir = Path(run_dir)
    spec_path = run_dir / "spec.json"
    if spec_path.exists():
        try:
            with open(spec_path, "r", encoding="utf-8") as f:
                spec = json.load(f)
        except Exception:
            return None
        outcome = spec.get("outcome", "")
        conditions = spec.get("conditions") or []
        negate = spec.get("negate_outcome", False)
        out = {"outcome": outcome, "conditions": conditions, "negate_outcome": negate}
        sum_path = _categorical_summary_path(run_dir)
        if sum_path:
            try:
                with open(sum_path, "r") as f:
                    long_sum = json.load(f)
                out["categorical_name"] = (
                    long_sum.get("categorical_analysis_name")
                    or long_sum.get("longitudinal_analysis_name")
                    or ""
                )
                out["years"] = long_sum.get("years") or []
            except Exception:
                pass
        return out
    # Fallback: from first year for categorical
    sum_path = _categorical_summary_path(run_dir)
    if sum_path:
        try:
            with open(sum_path, "r") as f:
                long_sum = json.load(f)
            years_list = long_sum.get("years") or []
            if years_list:
                subdir = Path(years_list[0].get("run_dir", ""))
                if not subdir.exists():
                    subdir = run_dir / str(years_list[0].get("year", ""))
                if subdir.exists() and (subdir / "spec.json").exists():
                    with open(subdir / "spec.json", "r", encoding="utf-8") as f:
                        spec = json.load(f)
                    return {
                        "outcome": spec.get("outcome", ""),
                        "conditions": spec.get("conditions") or [],
                        "negate_outcome": spec.get("negate_outcome", False),
                        "categorical_name": (
                            long_sum.get("categorical_analysis_name")
                            or long_sum.get("longitudinal_analysis_name")
                            or ""
                        ),
                        "years": years_list,
                    }
        except Exception:
            pass
    return None


def _read_diagnostics(run_dir):
    """Read diagnostics and log tail from run directory for display when solutions are empty."""
    out = {"out_counts": None, "errors": [], "log_tail": "", "hint": None}
    results_path = run_dir / "results.json"
    if results_path.exists():
        try:
            with open(results_path, "r") as f:
                results = json.load(f)
            diag = results.get("diagnostics") or {}
            out["out_counts"] = diag.get("truth_table_out_counts")
            out["hint"] = diag.get("hint")
            errs = diag.get("minimization_errors") or {}
            for k, v in errs.items():
                if v:
                    out["errors"].append(f"{k}: {v}")
        except Exception:
            pass
    log_path = run_dir / "logs.txt"
    if log_path.exists():
        try:
            with open(log_path, "r") as f:
                lines = f.readlines()
            out["log_tail"] = "".join(lines[-25:]) if len(lines) > 25 else "".join(lines)
        except Exception:
            pass
    return out


def _sort_year_key(y):
    """Sort key for year (numeric when possible)."""
    v = y.get("year", "?")
    if isinstance(v, (int, float)):
        return (0, float(v))
    s = str(v).strip()
    if s.replace("-", "").isdigit():
        return (0, float(s))
    return (1, 0)


def _fmt_metric(x):
    """Format a numeric metric for display."""
    if x is None or (isinstance(x, float) and (x != x or x == float("inf"))):
        return "—"
    try:
        return f"{float(x):.3f}".rstrip("0").rstrip(".")
    except (TypeError, ValueError):
        return str(x) if x != "" else "—"


def _table_to_html(rows, columns=None):
    """Turn list of dicts into HTML table string. columns = list of keys (order); if None, use first row keys."""
    if not rows:
        return "<p class=\"text-muted\">No data.</p>"
    cols = columns or list(rows[0].keys())
    thead = "".join(f"<th>{html_escape(str(c))}</th>" for c in cols)
    trs = []
    for r in rows:
        trs.append("".join(f"<td>{html_escape(str(r.get(c, '')))}</td>" for c in cols))
    body = "".join(f"<tr>{t}</tr>" for t in trs)
    return f"<table class=\"export-table\"><thead><tr>{thead}</tr></thead><tbody>{body}</tbody></table>"


def _build_categorical_export_html(run_dir, years_list):
    """Build full HTML for categorical export: aggregate tables, necessity scores + charts + definitions, analytics sections, cross-year interpretation, per-year blocks.
    Returns (html_string, use_plotly) so caller can add Plotly script when needed."""
    run_dir = Path(run_dir)
    parts = []
    use_plotly = False
    parts.append("<h2>Categorical results</h2>")
    parts.append(f"<p>{len(years_list)} year(s). Below: aggregate tables, categorical analytics, cross-year interpretation, and expandable per-year results.</p>")

    # Aggregate tables
    config_data, config_tooltip_data, core_peripheral_data, necessity_data, interpretation_data, necessity_scores_table_data, year_labels = (None, None, [], [], [], [], [])
    result = _build_aggregate_tables(years_list)
    if result is not None:
        config_data, config_tooltip_data, core_peripheral_data, necessity_data, interpretation_data, necessity_scores_table_data, year_labels = result
    if not year_labels:
        year_labels = [str(y.get("year", "?")) for y in years_list]

    if config_data and year_labels:
        parts.append("<h3>Aggregate results</h3>")
        # Configurations by year
        config_cols = ["Configuration"] + [str(yr) for yr in year_labels]
        parts.append("<h4>Configurations by year</h4>")
        parts.append("<p class=\"text-muted\" style=\"color:#6c757d;\">Parsimonious configurations: ✓ = present in that year. Hover for consistency and coverage.</p>")
        parts.append(_table_to_html(config_data, config_cols))
        # Necessity scores by year: definitions first, then tables, then charts
        if necessity_scores_table_data:
            parts.append("<h4>Necessity scores by year</h4>")
            parts.append("""<div class="section" style="margin-bottom:1rem;">
<p><strong>What do these scores mean?</strong></p>
<p><strong>Necessity consistency</strong> answers: when the outcome is present, how often is the condition also present? It is the proportion of outcome membership "covered" by the condition (formula: sum of min(condition, outcome) ÷ sum of outcome). Values close to 1 mean the condition is almost always present when the outcome is present, which is consistent with necessity. <em>Example: If the outcome is "high growth" and the condition is "strong R&D", a consistency of 0.92 means that in 92% of the cases where growth is high, R&D is also strong—so strong R&D is a plausible necessary condition for high growth.</em></p>
<p><strong>Necessity coverage</strong> answers: of all the condition's membership, how much coincides with the outcome? It is the proportion of the condition's membership that "covers" the outcome (formula: sum of min(condition, outcome) ÷ sum of condition). High coverage means the condition is not trivially necessary. <em>Example: A condition that is almost always present (e.g. "located in Europe" for a European sample) would have very high consistency but low coverage, because most cases have the condition regardless of the outcome—so it is not informative. A condition with both high consistency and reasonable coverage is a substantively relevant necessary condition.</em></p>
</div>""")
            predictors_sorted = sorted(set(r["Condition"] for r in necessity_scores_table_data))
            cons_rows = []
            cov_rows = []
            for cond in predictors_sorted:
                row_cons = {"Predictor": cond}
                row_cov = {"Predictor": cond}
                for yr in year_labels:
                    v = next((r["Consistency_Nec"] for r in necessity_scores_table_data if r["Condition"] == cond and r["Year"] == yr), None)
                    row_cons[yr] = _fmt_metric(v) if v is not None else "—"
                    vc = next((r["Coverage_Nec"] for r in necessity_scores_table_data if r["Condition"] == cond and r["Year"] == yr), None)
                    row_cov[yr] = _fmt_metric(vc) if vc is not None else "—"
                cons_rows.append(row_cons)
                cov_rows.append(row_cov)
            nec_cols = ["Predictor"] + [str(yr) for yr in year_labels]
            parts.append("<h4>Necessity consistency by year</h4>")
            parts.append("<p class=\"text-muted\" style=\"color:#6c757d;\">Rows = predictors; columns = years. Proportion of outcome membership covered by the condition.</p>")
            parts.append(_table_to_html(cons_rows, nec_cols))
            parts.append("<h4>Necessity coverage by year</h4>")
            parts.append("<p class=\"text-muted\" style=\"color:#6c757d;\">Rows = predictors; columns = years. Proportion of condition membership that covers the outcome.</p>")
            parts.append(_table_to_html(cov_rows, nec_cols))
            # Plotly line charts (embed as interactive HTML)
            if HAS_PLOTLY and necessity_scores_table_data:
                try:
                    years_sorted = sorted(year_labels, key=lambda y: (float(y) if str(y).replace("-", "").replace(".", "").isdigit() else 0))
                    conditions_in_data = sorted(set(r["Condition"] for r in necessity_scores_table_data))

                    def _sort_pts_by_year(pts):
                        return sorted(pts, key=lambda p: years_sorted.index(p[0]) if p[0] in years_sorted else 999)

                    fig_cons = go.Figure()
                    for cond in conditions_in_data:
                        pts = [(r["Year"], r["Consistency_Nec"]) for r in necessity_scores_table_data if r["Condition"] == cond]
                        if pts:
                            pts = _sort_pts_by_year(pts)
                            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                            fig_cons.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", name=cond))
                    fig_cons.update_layout(title="Necessity consistency by year", xaxis_title="Year", yaxis_title="Consistency_Nec", yaxis_range=[0, 1.05], legend_title="Condition")
                    parts.append("<div class=\"section\">" + fig_cons.to_html(full_html=False, include_plotlyjs=False) + "</div>")

                    fig_cov = go.Figure()
                    for cond in conditions_in_data:
                        pts = [(r["Year"], r["Coverage_Nec"]) for r in necessity_scores_table_data if r["Condition"] == cond]
                        if pts:
                            pts = _sort_pts_by_year(pts)
                            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                            fig_cov.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", name=cond))
                    fig_cov.update_layout(title="Necessity coverage by year", xaxis_title="Year", yaxis_title="Coverage_Nec", yaxis_range=[0, 1.05], legend_title="Condition")
                    parts.append("<div class=\"section\">" + fig_cov.to_html(full_html=False, include_plotlyjs=False) + "</div>")
                    use_plotly = True
                except Exception:
                    pass
        # Core and peripheral by year
        core_peripheral_cols = ["Year", "Core conditions", "Peripheral conditions"]
        if core_peripheral_data:
            parts.append("<h4>Core and peripheral conditions by year</h4>")
            parts.append("<p class=\"text-muted\" style=\"color:#6c757d;\">Core = in both parsimonious and intermediate; peripheral = only in intermediate. <em>Example: In a given year, if a solution has config A*B (parsimonious) and A*B*C (intermediate), A and B are core, C is peripheral.</em></p>")
            parts.append(_table_to_html(core_peripheral_data, core_peripheral_cols))

    # Categorical analytics (expandable sections)
    configs_by_year, necessity_by_year, cases_by_year = _build_categorical_analytics_data(years_list)
    if configs_by_year and year_labels:
        # (1) Solution Stability
        try:
            stab_series, stab_matches = solution_stability(configs_by_year, use_parsimonious=True)
            stab_rows = [{"Year transition": f"{s['year_from']} → {s['year_to']}", "Stability": _fmt_metric(s.get("stability"))} for s in stab_series]
            stab_html = "<p class=\"text-muted\" style=\"color:#6c757d;\">Solution stability measures how similar the configuration recipes are from one year to the next. A stable system has similar pathways recurring; an evolving system shows changing recipes. The score is a coverage-weighted average of configuration similarities.</p>"
            stab_html += "<p><strong>Table 1 — Year-to-year stability:</strong> Each row is one adjacent year pair. Stability = weighted average of best config-to-config similarities (0 = no similarity, 1 = identical).</p>"
            stab_html += _table_to_html(stab_rows)
            if stab_matches:
                match_cols = ["Year", "Config", "Best_match_year", "Best_match", "Similarity", "Raw_coverage"]
                stab_html += "<h4>Config-to-config best match (by year)</h4><p><strong>What this table shows:</strong> For each configuration in a given year, we find the configuration in the next year that is most similar (same and absent conditions match). <strong>Config-to-config best match</strong> = that most-similar configuration in the next year. <strong>Best_match_year</strong> = the year (t+1). Similarity = Jaccard on signed condition sets (1 = identical recipe). Raw_coverage = that config's raw coverage in its year.</p>" + _table_to_html(stab_matches[:50], match_cols)
            parts.append("<details><summary>(1) Solution Stability</summary><div class=\"section\">" + stab_html + "</div></details>")
        except Exception:
            pass
        # (2) Dominance Concentration
        try:
            conc_data = dominance_concentration(configs_by_year)
            conc_rows = [{"Year": r["Year"], "Gini": _fmt_metric(r.get("Gini")), "HHI": _fmt_metric(r.get("HHI")), "Dominant share": _fmt_metric(r.get("Dominant_share"))} for r in conc_data]
            conc_html = "<p class=\"text-muted\" style=\"color:#6c757d;\">Dominance concentration measures whether explanatory power is concentrated in a few configurations or distributed across many (equifinality balance).</p>"
            conc_html += "<p><strong>How we compute the table:</strong> For each year we take the <em>raw coverage</em> of each parsimonious solution configuration. We normalize to shares: p_j = raw_coverage_j / Σ(raw_coverage). <strong>Gini</strong> is from this distribution (0 = even, 1 = one dominates). <strong>HHI</strong> (Herfindahl–Hirschman Index) = sum of squared shares. <strong>Dominant share</strong> = largest single configuration's share.</p>"
            conc_html += _table_to_html(conc_rows)
            parts.append("<details><summary>(2) Dominance Concentration</summary><div class=\"section\">" + conc_html + "</div></details>")
        except Exception:
            pass
        # (3) Outcome-Threshold Necessity
        try:
            thresholds = DEFAULT_OUTCOME_THRESHOLDS
            otn_by_threshold = {}
            for year_key, cases_df, outcome_col, cond_list in cases_by_year:
                otn = outcome_threshold_necessity(cases_df, outcome_col, cond_list, thresholds)
                for r in otn:
                    tau = r["Threshold"]
                    if tau not in otn_by_threshold:
                        otn_by_threshold[tau] = {}
                    key = r["Condition"]
                    if key not in otn_by_threshold[tau]:
                        otn_by_threshold[tau][key] = {}
                    otn_by_threshold[tau][key][year_key] = r.get("ConsNec")
            otn_parts = []
            for tau in sorted(otn_by_threshold.keys()):
                preds = sorted(otn_by_threshold[tau].keys())
                rows = []
                for p in preds:
                    by_yr = otn_by_threshold[tau][p]
                    vals_ordered = [by_yr.get(yr) for yr in year_labels]
                    vals_numeric = [float(x) for x in vals_ordered if x is not None and not (isinstance(x, float) and np.isnan(x))]
                    row = {"Predictor": p}
                    for yr in year_labels:
                        row[yr] = _fmt_metric(by_yr.get(yr))
                    if vals_numeric:
                        row["Mean"] = _fmt_metric(float(np.mean(vals_numeric)))
                        row["Median"] = _fmt_metric(float(np.median(vals_numeric)))
                        row["Range"] = _fmt_metric(float(np.max(vals_numeric) - np.min(vals_numeric)))
                        if len(vals_ordered) >= 2 and vals_ordered[0] is not None and vals_ordered[-1] is not None:
                            slope = (float(vals_ordered[-1]) - float(vals_ordered[0])) / (len(vals_ordered) - 1)
                            row["Slope"] = _fmt_metric(slope)
                        else:
                            row["Slope"] = "—"
                    else:
                        row["Mean"] = row["Median"] = row["Range"] = row["Slope"] = "—"
                    rows.append(row)
                cols_otn = ["Predictor"] + [str(yr) for yr in year_labels] + ["Mean", "Median", "Range", "Slope"]
                otn_parts.append(f"<h4>Outcome threshold τ = {html_escape(str(tau))}</h4>" + _table_to_html(rows, cols_otn))
            if otn_parts:
                parts.append("<details><summary>(3) Outcome-Threshold Necessity</summary><div class=\"section\">" + "".join(otn_parts) + "</div></details>")
        except Exception:
            pass
        # (4) Substitution Mapping
        try:
            sub_all = []
            for year_key, configs in configs_by_year:
                if not configs:
                    continue
                conds = sorted(set().union(*(set((c.get("term_par") or c.get("term_int") or {}).keys()) for c in configs)))
                if not conds:
                    continue
                sub_rows = substitution_mapping(configs, conds)
                for r in sub_rows[:10]:
                    sc = r.get("substitution_score")
                    try:
                        sc_num = float(sc) if sc is not None else 0
                    except (TypeError, ValueError):
                        sc_num = 0
                    sub_all.append({"Year": year_key, "Literal_A": r["Literal_A"], "Literal_B": r["Literal_B"], "_score": sc_num, "substitution_score": _fmt_metric(sc), "prevalence_A": _fmt_metric(r.get("prevalence_A")), "prevalence_B": _fmt_metric(r.get("prevalence_B")), "cooccur": _fmt_metric(r.get("cooccur"))})
            sub_all.sort(key=lambda x: (-x.get("_score", 0), x["Year"]))
            sub_table_data = [{"Year": r["Year"], "Literal_A": r["Literal_A"], "Literal_B": r["Literal_B"], "substitution_score": r["substitution_score"], "prevalence_A": r["prevalence_A"], "prevalence_B": r["prevalence_B"], "cooccur": r["cooccur"]} for r in sub_all[:25]]
            if sub_table_data:
                sub_cols = ["Year", "Literal_A", "Literal_B", "substitution_score", "prevalence_A", "prevalence_B", "cooccur"]
                parts.append("<details><summary>(4) Substitution Mapping</summary><div class=\"section\">" + _table_to_html(sub_table_data, sub_cols) + "</div></details>")
        except Exception:
            pass
        # (5) Constraint Tightening
        try:
            constraint_data = constraint_tightening(necessity_by_year, nec_cons_th=0.90, nec_cov_th=0.10)
            cstr_rows = [{"Year": r["Year"], "NecessaryCount": r["NecessaryCount"], "ConstraintStrength": _fmt_metric(r.get("ConstraintStrength"))} for r in constraint_data]
            if cstr_rows:
                parts.append("<details><summary>(5) Constraint Tightening / Relaxation</summary><div class=\"section\">" + _table_to_html(cstr_rows, ["Year", "NecessaryCount", "ConstraintStrength"]) + "</div></details>")
        except Exception:
            pass
        # (6) Causal Phase Transitions
        try:
            conc_for_phase = dominance_concentration(configs_by_year)
            constraint_for_phase = constraint_tightening(necessity_by_year)
            stab_for_phase = solution_stability(configs_by_year)[0]
            transitions = causal_phase_transitions(stab_for_phase, conc_for_phase, constraint_for_phase, necessity_by_year)
            trans_items = ["Candidate transition at " + str(t["year"]) + ": " + ", ".join(t.get("evidence") or []) for t in transitions if t.get("is_transition")]
            all_boundaries = [str(t.get("year_prev", "")) + " → " + str(t["year"]) + ": " + (", ".join(t.get("evidence") or []) or "no large changes") + (" (flagged)" if t.get("is_transition") else " (not flagged)") for t in transitions]
            trans_html = "<h4>Candidate transition years</h4><ul>" + "".join(f"<li>{html_escape(s)}</li>" for s in trans_items) + "</ul>" if trans_items else "<p>No candidate breakpoints detected.</p>"
            trans_html += "<h4>All year boundaries tested</h4><ul>" + "".join(f"<li>{html_escape(s)}</li>" for s in all_boundaries) + "</ul>"
            parts.append("<details><summary>(6) Causal Phase Transitions</summary><div class=\"section\">" + trans_html + "</div></details>")
        except Exception:
            pass

    # Cross-Year Interpretation
    cross_year_rows = _cross_year_interpretation(years_list, run_dir)
    if cross_year_rows:
        interp_cols = ["Role", "Description", "Predictors"] if cross_year_rows and "Description" in (cross_year_rows[0] or {}) else ["Role", "Predictors"]
        parts.append("<h3>Cross-Year Interpretation</h3>")
        parts.append("<p class=\"text-muted\" style=\"color:#6c757d;\">Stable cores, emerging/disappearing predictors, and persistent necessary conditions across years.</p>")
        parts.append(_table_to_html(cross_year_rows, interp_cols))

    # Year-by-year results
    parts.append("<h3>Year-by-year results</h3>")
    parts.append("<p>Expand each year for solution tables, necessity analysis, truth table, and validation.</p>")
    for y in years_list:
        year_label = str(y.get("year", "?"))
        subdir = Path(y.get("run_dir", ""))
        if not subdir.exists():
            parts.append(f"<details><summary>▶ {html_escape(year_label)} Results</summary><p>Run dir not found.</p></details>")
            continue
        year_html = _build_single_run_export_html(subdir)
        parts.append(f"<details><summary>▶ {html_escape(year_label)} Results</summary><div class=\"section\">{year_html}</div></details>")

    return "\n".join(parts), use_plotly


def _model_tested_export_html(run_dir):
    """Return HTML string for 'Model tested' block for export."""
    model = _model_tested_from_run(run_dir)
    if not model:
        return ""
    outcome = model.get("outcome", "") or "—"
    conditions = model.get("conditions") or []
    negate = model.get("negate_outcome", False)
    outcome_label = f"~{html_escape(outcome)}" if negate else html_escape(outcome)
    conds_str = ", ".join(html_escape(c) for c in conditions) if conditions else "—"
    parts = [f"<h3>Model tested</h3><p><strong>Outcome:</strong> {outcome_label}</p><p><strong>Conditions:</strong> {conds_str}</p>"]
    if model.get("years"):
        name = model.get("categorical_name", "")
        years = model["years"]
        parts.append(f"<p class=\"text-muted\" style=\"color:#6c757d;\"><strong>Categorical:</strong> {html_escape(name or '')} {len(years)} year(s) — {', '.join(html_escape(str(y.get('year', '?'))) for y in years)}</p>")
    return "<div class=\"section border rounded p-3 mb-4\" style=\"background:#f8f9fa;\">" + "".join(parts) + "</div>"


def _build_results_export_html(run_dir):
    """Build a standalone HTML document (string) of the results page for offline viewing. All sections in <details>."""
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        return None
    base_css = """
    .export-table { border-collapse: collapse; width: 100%; margin: 0.5rem 0; }
    .export-table th, .export-table td { border: 1px solid #dee2e6; padding: 6px 10px; text-align: left; }
    .export-table th { font-weight: bold; background: #f8f9fa; }
    details { margin: 0.5rem 0; border: 1px solid #dee2e6; border-radius: 4px; }
    summary { cursor: pointer; font-weight: bold; padding: 8px 12px; }
    .section { margin-bottom: 1.5rem; }
    pre { background: #f5f5f5; padding: 12px; overflow-x: auto; font-size: 0.85rem; }
    """
    sum_path_export = _categorical_summary_path(run_dir)
    use_plotly = False
    if sum_path_export:
        try:
            with open(sum_path_export, "r") as f:
                long_sum = json.load(f)
        except Exception:
            long_sum = {}
        years_list = long_sum.get("years") or []
        if years_list:
            years_list = sorted(years_list, key=_sort_year_key)
            body, use_plotly = _build_categorical_export_html(run_dir, years_list)
        else:
            body = _build_single_run_export_html(run_dir)
    else:
        body = _build_single_run_export_html(run_dir)
    model_block = _model_tested_export_html(run_dir)
    title = "fsQCA Results"
    plotly_script = '<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>' if use_plotly else ''
    html_str = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{html_escape(title)}</title>
<style>{base_css}</style>
{plotly_script}
</head>
<body style="font-family: system-ui, sans-serif; max-width: 900px; margin: 2rem auto; padding: 0 1rem;">
<h1>{html_escape(title)}</h1>
<p class=\"text-muted\" style=\"color: #6c757d;\">Exported for offline viewing. All sections are expandable. Charts are interactive when Plotly loads.</p>
{model_block}
{body}
</body>
</html>"""
    return html_str


def _build_single_run_export_html(run_dir):
    """Build HTML string for one run (cross-section or one year in categorical)."""
    run_dir = Path(run_dir)
    parts = []
    results_path = run_dir / "results.json"
    summary = {}
    if results_path.exists():
        try:
            with open(results_path, "r") as f:
                results = json.load(f)
            summary = results.get("summary") or {}
        except Exception:
            pass
    oc = summary.get("overall_consistency")
    ov = summary.get("overall_coverage")
    sol_path = run_dir / "solutions.json"
    if not sol_path.exists():
        parts.append("<p>No solutions.json.</p>")
        return "\n".join(parts)
    with open(sol_path, "r") as f:
        sol = json.load(f)
    par = sol.get("parsimonious") or {}
    terms = par.get("terms") or []
    if oc is None:
        oc = par.get("overall_consistency")
    if ov is None:
        ov = par.get("overall_coverage")
    parts.append("<div class=\"section\"><h3>Summary</h3><ul>")
    parts.append(f"<li>Parsimonious configurations: {html_escape(str(len(terms) if terms else 'N/A'))}</li>")
    parts.append(f"<li>Overall consistency: {html_escape(_fmt_num(oc))}</li>")
    parts.append(f"<li>Overall coverage: {html_escape(_fmt_num(ov))}</li></ul></div>")
    # Section A
    if terms:
        rows = [{"Configuration": t.get("term", ""), "Raw Coverage": _fmt_num(t.get("raw_coverage")), "Unique Coverage": _fmt_num(t.get("unique_coverage")), "Consistency": _fmt_num(t.get("consistency"))} for t in terms]
        parts.append("""<div class="section"><h3>Solution table</h3>
<p class="text-muted" style="color:#6c757d;">Primary fsQCA solution output (parsimonious). <em>Example: Raw coverage = share of outcome membership explained by this configuration; unique coverage = share explained only by this configuration; consistency = degree to which cases in the configuration show the outcome (e.g. 0.85 means 85% of membership in this path is in the outcome).</em></p>
""" + _table_to_html(rows) + "</div>")
    # Section B
    cp_list = _core_peripheral_from_solutions(sol, sol.get("conditions") or [])
    if cp_list:
        rows = [{"Configuration": item.get("term_str", item.get("config_id", "")), "Core Conditions": ", ".join(item.get("core", [])) or "—", "Peripheral Conditions": ", ".join(item.get("peripheral", [])) or "—"} for item in cp_list]
        parts.append("""<div class="section"><h3>Core vs peripheral (configuration-level)</h3>
<p class="text-muted" style="color:#6c757d;">Core = in BOTH parsimonious and intermediate. Peripheral = ONLY in intermediate. Match by condition overlap. <em>Example: If configuration A*B*~C appears in parsimonious and A*B*~C*D in intermediate, then A, B, ~C are core (in both) and D is peripheral (only in intermediate).</em></p>
""" + _table_to_html(rows) + "</div>")
    # Section C (necessity) — optional
    cases_df, _, _ = _load_cases_for_run(run_dir)
    outcome = sol.get("outcome", "OUT")
    conditions = sol.get("conditions") or []
    spec = {}
    if (run_dir / "spec.json").exists():
        try:
            with open(run_dir / "spec.json", "r", encoding="utf-8") as f:
                spec = json.load(f)
        except Exception:
            pass
    if cases_df is not None and outcome in cases_df.columns and conditions:
        try:
            nec_cons = float(spec.get("nec_cons_threshold", 0.90))
            nec_cov = float(spec.get("nec_cov_threshold", 0.10))
            nec_df, _ = compute_necessity_with_checks(cases_df, outcome, conditions, threshold_cons=nec_cons, threshold_cov=nec_cov)
            if not nec_df.empty:
                rows = nec_df.to_dict("records")
                cols = list(rows[0].keys()) if rows else []
                nec_cons = float(spec.get("nec_cons_threshold", 0.90))
                nec_cov = float(spec.get("nec_cov_threshold", 0.10))
                parts.append(f"""<div class="section"><h3>Necessity analysis</h3>
<p class="text-muted" style="color:#6c757d;">Consistency_Nec = sum(min(X,Y))/sum(Y). Coverage_Nec = sum(min(X,Y))/sum(X). Necessary? = TRUE if Cons_Nec ≥ {nec_cons} and Cov_Nec ≥ {nec_cov}. <em>Example: If condition X has Cons_Nec = 0.95 and Cov_Nec = 0.40, then in 95% of outcome membership X is present (consistent with necessity), and 40% of X's membership overlaps with the outcome (non-trivial).</em></p>
""" + _table_to_html(rows, cols) + "</div>")
        except Exception:
            pass
    # Section D (configurational interpretation)
    if cp_list and conditions:
        roles = _interpretation_roles(cp_list, conditions)
        if roles:
            parts.append("""<div class="section"><h3>Configurational interpretation</h3>
<p class="text-muted" style="color:#6c757d;">Roles: Recurring Core (core in all years), Role Shifting (core in some, peripheral in others), Contextual / Always Peripheral, Irrelevant (absent). <em>Example: If 'R&D' is core in configs C1 and C2 but peripheral in C3, its role is Role Shifting; if it is core in C1, C2, and C3, it is Recurring Core.</em></p>
""" + _table_to_html(roles, ["Predictor", "Role", "Supporting Configurations"]) + "</div>")
    # Truth table
    tt_path = run_dir / "truth_table.csv"
    if tt_path.exists():
        try:
            df = pd.read_csv(tt_path)
            df.insert(0, "Index", range(1, len(df) + 1))
            rows = df.to_dict("records")
            cols = list(rows[0].keys()) if rows else []
            parts.append("<div class=\"section\"><h3>Truth table</h3><p class=\"text-muted\">Rows in bold match OUT = 1.</p>" + _table_to_html(rows, cols) + "</div>")
        except Exception:
            pass
    # Validation (R output) in details
    val_parts = []
    for fname, label in [("spec.json", "Spec"), ("truth_table.csv", "Truth table"), ("solutions.json", "Solutions JSON"), ("logs.txt", "R log")]:
        path = run_dir / fname
        if not path.exists():
            continue
        try:
            if path.suffix.lower() == ".json":
                with open(path, "r", encoding="utf-8") as f:
                    raw = json.dumps(json.load(f), indent=2)
            else:
                with open(path, "r", encoding="utf-8", errors="replace") as f:
                    raw = f.read()
        except Exception as e:
            raw = f"(Could not read: {e})"
        val_parts.append(f"<h4>{html_escape(label)}</h4><pre>{html_escape(raw)}</pre>")
    if val_parts:
        parts.append("<details><summary>Validation — R output files</summary><div class=\"section\">" + "".join(val_parts) + "</div></details>")
    return "\n".join(parts)


def _cross_year_interpretation(years_list, parent_dir):
    """Build Cross-Year Interpretation: stable cores, emerging, disappearing, persistent necessary. Returns list of {Role, Predictors}."""
    all_conditions = set()
    years_core = {}  # base condition -> set of year keys where it is core in ≥1 config
    years_present = {}  # base condition -> set of year keys where it appears in any solution term
    years_necessary = {}  # base condition -> set of year keys where it or ~c is necessary
    year_keys = []
    for y in years_list:
        year = y.get("year", "?")
        year_key = str(year)
        year_keys.append(year_key)
        subdir = Path(y.get("run_dir", ""))
        if not subdir.exists():
            continue
        sol_path = subdir / "solutions.json"
        if not sol_path.exists():
            continue
        try:
            with open(sol_path, "r") as f:
                sol = json.load(f)
        except Exception:
            continue
        conditions = sol.get("conditions") or []
        all_conditions.update(conditions)
        cp_list = _core_peripheral_from_solutions(sol, conditions)
        for c in conditions:
            years_core.setdefault(c, set())
            years_present.setdefault(c, set())
        for item in cp_list:
            for label in (item.get("core") or []) + (item.get("peripheral") or []):
                base = label.lstrip("~")
                if base in years_present:
                    years_present[base].add(year_key)
                if label in (item.get("core") or []):
                    if base in years_core:
                        years_core[base].add(year_key)
        cases_df, out_col, cond_list = _load_cases_for_run(subdir)
        if cases_df is not None and out_col and cond_list:
            spec = {}
            if (subdir / "spec.json").exists():
                try:
                    with open(subdir / "spec.json", "r") as f:
                        spec = json.load(f)
                except Exception:
                    pass
            nec_cons = float(spec.get("nec_cons_threshold", 0.90))
            nec_cov = float(spec.get("nec_cov_threshold", 0.10))
            try:
                nec_df, _ = compute_necessity_with_checks(cases_df, out_col, cond_list, threshold_cons=nec_cons, threshold_cov=nec_cov)
                nec_yes = nec_df[nec_df["Necessary?"] == "TRUE"] if not nec_df.empty else []
                for _, r in nec_yes.iterrows():
                    cond_name = r.get("Condition", "")
                    base = cond_name.lstrip("~")
                    if base in conditions:
                        years_necessary.setdefault(base, set()).add(year_key)
            except Exception:
                pass
    if not year_keys:
        return []
    year_keys_sorted = sorted(year_keys, key=lambda k: (float(k) if (str(k).replace("-", "").replace(".", "").isdigit()) else 0))
    first_year = year_keys_sorted[0]
    last_year = year_keys_sorted[-1]
    stable_cores = [c for c in all_conditions if len(years_core.get(c, set())) >= 2]
    emerging = [c for c in all_conditions if years_present.get(c) and first_year not in years_present.get(c, set())]
    disappearing = [c for c in all_conditions if years_present.get(c) and last_year not in years_present.get(c, set())]
    persistent_nec = [c for c in all_conditions if len(years_necessary.get(c, set())) >= 2]
    result = []
    if stable_cores:
        result.append({"Role": "Stable cores", "Description": "Core in ≥2 years", "Predictors": ", ".join(sorted(stable_cores))})
    if emerging:
        result.append({"Role": "Emerging predictors", "Description": "First appear in a later year", "Predictors": ", ".join(sorted(emerging))})
    if disappearing:
        result.append({"Role": "Disappearing predictors", "Description": "Absent in final year", "Predictors": ", ".join(sorted(disappearing))})
    if persistent_nec:
        result.append({"Role": "Persistent necessary conditions", "Description": "Necessary in ≥2 years", "Predictors": ", ".join(sorted(persistent_nec))})
    if not result:
        result.append({"Role": "—", "Description": "No cross-year patterns detected.", "Predictors": "—"})
    return result


def _build_aggregate_tables(years_list):
    """Build data for four aggregate tables: (1) configurations only, (2) core & peripheral by year, (3) necessary by year, (4) configurational interpretation (predictor × year, supporting configs).
    Returns (config_data, config_tooltip_data, core_peripheral_data, necessity_data, interpretation_data, year_labels) or (None, None, [], [], [], []) if no data."""
    year_terms = {}
    year_term_metrics = {}
    year_core_summary = {}
    year_peripheral_summary = {}
    year_necessary_summary = {}
    year_necessity_scores = {}  # year_key -> list of {Condition, ConsNec, CovNec}
    year_predictor_configs = {}  # year_key -> { "A": ["C1","C2"], "~A": [], ... }
    all_conditions_set = set()
    for y in years_list:
        year = y.get("year", "?")
        year_key = str(year)
        subdir = Path(y.get("run_dir", ""))
        if not subdir.exists():
            continue
        sol_path = subdir / "solutions.json"
        terms_set = set()
        term_metrics = {}
        core_parts = []
        per_parts = []
        necessary_parts = []
        predictor_configs = {}  # predictor label -> list of config ids
        if sol_path.exists():
            try:
                with open(sol_path, "r") as f:
                    sol = json.load(f)
                conditions = sol.get("conditions") or []
                all_conditions_set.update(conditions)
                par = sol.get("parsimonious") or {}
                for t in par.get("terms") or []:
                    term_str = t.get("term", "")
                    if term_str:
                        terms_set.add(term_str)
                        term_metrics[term_str] = {
                            "consistency": t.get("consistency"),
                            "raw_coverage": t.get("raw_coverage"),
                            "unique_coverage": t.get("unique_coverage"),
                        }
                cp_list = _core_peripheral_from_solutions(sol, conditions)
                for item in cp_list:
                    cid = item.get("config_id", "")
                    for label in (item.get("core") or []) + (item.get("peripheral") or []):
                        if label not in predictor_configs:
                            predictor_configs[label] = []
                        if cid and cid not in predictor_configs[label]:
                            predictor_configs[label].append(cid)
                for item in cp_list:
                    if item["core"]:
                        core_parts.append(f"{item['config_id']}: {', '.join(item['core'])}")
                    if item["peripheral"]:
                        per_parts.append(f"{item['config_id']}: {', '.join(item['peripheral'])}")
                cases_df, out_col, cond_list = _load_cases_for_run(subdir)
                if cases_df is not None and out_col and cond_list:
                    spec = {}
                    if (subdir / "spec.json").exists():
                        try:
                            with open(subdir / "spec.json", "r") as f:
                                spec = json.load(f)
                        except Exception:
                            pass
                    nec_cons = float(spec.get("nec_cons_threshold", 0.90))
                    nec_cov = float(spec.get("nec_cov_threshold", 0.10))
                    try:
                        nec_df, _ = compute_necessity_with_checks(cases_df, out_col, cond_list, threshold_cons=nec_cons, threshold_cov=nec_cov)
                        nec_yes = nec_df[nec_df["Necessary?"] == "TRUE"] if not nec_df.empty else []
                        necessary_parts = [f"{r['Condition']}({r['ConsNec']})" for _, r in nec_yes.iterrows()]
                        if not nec_df.empty:
                            year_necessity_scores[year_key] = [
                                {"Condition": r["Condition"], "ConsNec": r["ConsNec"], "CovNec": r["CovNec"]}
                                for _, r in nec_df.iterrows()
                            ]
                        else:
                            year_necessity_scores[year_key] = []
                    except Exception:
                        year_necessity_scores[year_key] = []
                else:
                    year_necessity_scores[year_key] = []
            except Exception:
                year_necessity_scores[year_key] = []
        else:
            year_necessity_scores[year_key] = []
        year_terms[year_key] = terms_set
        year_term_metrics[year_key] = term_metrics
        year_core_summary[year_key] = "; ".join(core_parts) if core_parts else "—"
        year_peripheral_summary[year_key] = "; ".join(per_parts) if per_parts else "—"
        year_necessary_summary[year_key] = ", ".join(necessary_parts) if necessary_parts else "—"
        year_predictor_configs[year_key] = predictor_configs
        if year_key not in year_necessity_scores:
            year_necessity_scores[year_key] = []
    if not year_terms:
        return None, None, [], [], [], [], []
    year_labels = [str(y.get("year", "?")) for y in years_list if str(y.get("year", "?")) in year_terms]
    all_configs = sorted(set(term for terms in year_terms.values() for term in terms))
    config_data = []
    config_tooltip_data = []
    for config in all_configs:
        row = {"Configuration": config}
        tip_row = {"Configuration": None}
        for yr in year_labels:
            if config in year_terms.get(yr, set()):
                row[yr] = "✓"
                m = year_term_metrics.get(yr, {}).get(config, {})
                tip_row[yr] = "\n".join([
                    f"Consistency: {_fmt_metric(m.get('consistency'))}",
                    f"Raw coverage: {_fmt_metric(m.get('raw_coverage'))}",
                    f"Unique coverage: {_fmt_metric(m.get('unique_coverage'))}",
                ])
            else:
                row[yr] = "—"
                tip_row[yr] = None
        config_data.append(row)
        config_tooltip_data.append(tip_row)
    core_peripheral_data = []
    for yr in year_labels:
        core_peripheral_data.append({
            "Year": yr,
            "Core conditions": year_core_summary.get(yr, "—"),
            "Peripheral conditions": year_peripheral_summary.get(yr, "—"),
        })
    necessity_data = []
    for yr in year_labels:
        necessity_data.append({
            "Year": yr,
            "Necessary conditions": year_necessary_summary.get(yr, "—"),
        })
    # Configurational interpretation: rows = each predictor and its negation, columns = year, cell = supporting configs
    interpretation_data = []
    for c in sorted(all_conditions_set):
        for label in (c, f"~{c}"):
            row = {"Predictor": label}
            for yr in year_labels:
                configs = year_predictor_configs.get(yr, {}).get(label, [])
                row[yr] = ", ".join(sorted(configs)) if configs else "—"
            interpretation_data.append(row)
    # Necessity scores by year (both scores): flat list for table and charts
    necessity_scores_table_data = []
    for yr in year_labels:
        for r in year_necessity_scores.get(yr, []):
            necessity_scores_table_data.append({
                "Year": yr,
                "Condition": r["Condition"],
                "Consistency_Nec": r["ConsNec"],
                "Coverage_Nec": r["CovNec"],
            })
    return config_data, config_tooltip_data, core_peripheral_data, necessity_data, interpretation_data, necessity_scores_table_data, year_labels


def _build_categorical_analytics_data(years_list):
    """Build per-year structures for categorical analytics. Returns (configs_by_year, necessity_by_year, cases_by_year)."""
    configs_by_year = []
    necessity_by_year = []
    cases_by_year = []
    for y in years_list:
        year_key = str(y.get("year", "?"))
        subdir = Path(y.get("run_dir", ""))
        if not subdir.exists():
            continue
        sol_path = subdir / "solutions.json"
        if not sol_path.exists():
            continue
        try:
            with open(sol_path, "r") as f:
                sol = json.load(f)
        except Exception:
            continue
        conditions = sol.get("conditions") or []
        configs = build_per_year_configs(year_key, sol, conditions)
        configs_by_year.append((year_key, configs))
        cases_df, outcome, cond_list = _load_cases_for_run(subdir)
        if cases_df is not None and outcome and cond_list:
            spec = {}
            if (subdir / "spec.json").exists():
                try:
                    with open(subdir / "spec.json", "r") as f:
                        spec = json.load(f)
                except Exception:
                    pass
            nec_cons = float(spec.get("nec_cons_threshold", 0.90))
            nec_cov = float(spec.get("nec_cov_threshold", 0.10))
            try:
                nec_df, _ = compute_necessity_with_checks(cases_df, outcome, cond_list, threshold_cons=nec_cons, threshold_cov=nec_cov)
                nec_list = [{"Condition": r["Condition"], "ConsNec": r["ConsNec"], "CovNec": r["CovNec"]} for _, r in nec_df.iterrows()]
            except Exception:
                nec_list = []
        else:
            nec_list = []
        necessity_by_year.append((year_key, nec_list))
        if cases_df is not None and outcome and cond_list:
            cases_by_year.append((year_key, cases_df, outcome, cond_list))
    return configs_by_year, necessity_by_year, cases_by_year


def _build_categorical_results_tables(parent_dir):
    """Categorical results: (1) Aggregate tables first (configs × years + summary rows), (2) Categorical analytics expandable, (3) year-by-year collapsible blocks, (4) Cross-Year Interpretation."""
    sum_path = _categorical_summary_path(parent_dir)
    if not sum_path:
        return None
    try:
        with open(sum_path, "r") as f:
            long_sum = json.load(f)
    except Exception:
        return None
    years_list = long_sum.get("years") or []
    if not years_list:
        return None
    years_list = sorted(years_list, key=_sort_year_key)
    store_data = None
    # 1) Aggregate results: tables + necessity scores + explanation + charts
    config_data, config_tooltip_data, core_peripheral_data, necessity_data, interpretation_data, necessity_scores_table_data, year_labels = _build_aggregate_tables(years_list)
    aggregate_section = html.Div()
    categorical_analytics_section = html.Div()
    if config_data is not None and year_labels:
        table_style = {"overflowX": "visible", "width": "100%"}
        cell_style = {"textAlign": "left", "padding": "8px 10px", "whiteSpace": "normal", "wordBreak": "break-word"}
        header_style = {"fontWeight": "bold", "whiteSpace": "normal", "wordBreak": "break-word"}
        config_columns = [{"name": "Configuration", "id": "Configuration"}] + [{"name": str(yr), "id": str(yr)} for yr in year_labels]
        table_config = html.Div([
            html.H6("Configurations by year", className="mb-2"),
            html.P("Parsimonious configurations: ✓ = present in that year. Hover for consistency and coverage.", className="text-muted small mb-2"),
            dash_table.DataTable(
                data=config_data,
                columns=config_columns,
                page_action="none",
                tooltip_data=config_tooltip_data,
                tooltip_duration=None,
                style_table=table_style,
                style_cell=cell_style,
                style_header=header_style,
            ),
        ], className="border rounded p-4 mb-4 bg-white")
        # Necessity scores by year: two sub-tables (consistency; coverage), explanation, two line charts
        necessity_scores_block = html.Div()
        if necessity_scores_table_data:
            # Build predictor × year for consistency and for coverage
            predictors_sorted = sorted(set(r["Condition"] for r in necessity_scores_table_data))
            consistency_rows = []
            coverage_rows = []
            for cond in predictors_sorted:
                row_cons = {"Predictor": cond}
                row_cov = {"Predictor": cond}
                for yr in year_labels:
                    val = next((r["Consistency_Nec"] for r in necessity_scores_table_data if r["Condition"] == cond and r["Year"] == yr), None)
                    row_cons[yr] = _fmt_metric(val) if val is not None else "—"
                    val_c = next((r["Coverage_Nec"] for r in necessity_scores_table_data if r["Condition"] == cond and r["Year"] == yr), None)
                    row_cov[yr] = _fmt_metric(val_c) if val_c is not None else "—"
                consistency_rows.append(row_cons)
                coverage_rows.append(row_cov)
            nec_columns = [{"name": "Predictor", "id": "Predictor"}] + [{"name": str(yr), "id": str(yr)} for yr in year_labels]
            table_nec_consistency = html.Div([
                html.H6("Necessity consistency by year", className="mb-2"),
                html.P("Rows = predictors; columns = years. Proportion of outcome membership covered by the condition.", className="text-muted small mb-2"),
                dash_table.DataTable(
                    data=consistency_rows,
                    columns=nec_columns,
                    page_action="none",
                    style_table=table_style,
                    style_cell=cell_style,
                    style_header=header_style,
                ),
            ], className="border rounded p-4 mb-4 bg-white")
            table_nec_coverage = html.Div([
                html.H6("Necessity coverage by year", className="mb-2"),
                html.P("Rows = predictors; columns = years. Proportion of condition membership that covers the outcome.", className="text-muted small mb-2"),
                dash_table.DataTable(
                    data=coverage_rows,
                    columns=nec_columns,
                    page_action="none",
                    style_table=table_style,
                    style_cell=cell_style,
                    style_header=header_style,
                ),
            ], className="border rounded p-4 mb-4 bg-white")
            # Description first (with examples), then the two sub-tables
            explanation = html.Div([
                html.H6("What do these scores mean?", className="mb-2"),
                html.P([
                    html.Strong("Necessity consistency "),
                    "answers: when the outcome is present, how often is the condition also present? It is the proportion of outcome membership \"covered\" by the condition (formula: sum of min(condition, outcome) ÷ sum of outcome). Values close to 1 mean the condition is almost always present when the outcome is present, which is consistent with necessity. ",
                    html.Em("Example: If the outcome is \"high growth\" and the condition is \"strong R&D\", a consistency of 0.92 means that in 92% of the cases where growth is high, R&D is also strong—so strong R&D is a plausible necessary condition for high growth."),
                ], className="mb-3"),
                html.P([
                    html.Strong("Necessity coverage "),
                    "answers: of all the condition's membership, how much coincides with the outcome? It is the proportion of the condition's membership that \"covers\" the outcome (formula: sum of min(condition, outcome) ÷ sum of condition). High coverage means the condition is not trivially necessary. ",
                    html.Em("Example: A condition that is almost always present (e.g. \"located in Europe\" for a European sample) would have very high consistency but low coverage, because most cases have the condition regardless of the outcome—so it is not informative. A condition with both high consistency and reasonable coverage is a substantively relevant necessary condition."),
                ], className="mb-0"),
            ], className="border rounded p-4 mb-4 bg-light")
            # Single wrapper for both sub-tables (keeps any reference to table_nec_scores valid)
            table_nec_scores = html.Div([table_nec_consistency, table_nec_coverage])
            chart_cons = html.Div()
            chart_cov = html.Div()
            if HAS_PLOTLY:
                years_sorted = sorted(year_labels, key=lambda y: (float(y) if str(y).replace("-", "").replace(".", "").isdigit() else 0))
                conditions_in_data = sorted(set(r["Condition"] for r in necessity_scores_table_data))
                def sort_by_year(pts):
                    return sorted(pts, key=lambda p: years_sorted.index(p[0]) if p[0] in years_sorted else 999)
                # Consistency_Nec over years (one line per condition)
                fig_cons = go.Figure()
                for cond in conditions_in_data:
                    pts = [(r["Year"], r["Consistency_Nec"]) for r in necessity_scores_table_data if r["Condition"] == cond]
                    if pts:
                        pts = sort_by_year(pts)
                        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                        fig_cons.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", name=cond))
                fig_cons.update_layout(title="Necessity consistency by year", xaxis_title="Year", yaxis_title="Consistency_Nec", yaxis_range=[0, 1.05], legend_title="Condition")
                chart_cons = html.Div([dcc.Graph(figure=fig_cons)], className="border rounded p-4 mb-4 bg-white")
                # Coverage_Nec over years
                fig_cov = go.Figure()
                for cond in conditions_in_data:
                    pts = [(r["Year"], r["Coverage_Nec"]) for r in necessity_scores_table_data if r["Condition"] == cond]
                    if pts:
                        pts = sort_by_year(pts)
                        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                        fig_cov.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", name=cond))
                fig_cov.update_layout(title="Necessity coverage by year", xaxis_title="Year", yaxis_title="Coverage_Nec", yaxis_range=[0, 1.05], legend_title="Condition")
                chart_cov = html.Div([dcc.Graph(figure=fig_cov)], className="border rounded p-4 mb-4 bg-white")
            necessity_scores_block = html.Div([
                html.H5("Necessity scores by year", className="mb-3"),
                explanation,
                table_nec_scores,
                chart_cons,
                chart_cov,
            ])
        table_core_peripheral = html.Div([
            html.H6("Core and peripheral conditions by year", className="mb-2"),
            html.P([
                "Core = in both parsimonious and intermediate; peripheral = only in intermediate. ",
                html.Em("Example: In a given year, if a solution has config A*B (parsimonious) and A*B*C (intermediate), A and B are core, C is peripheral."),
            ], className="text-muted small mb-2"),
            dash_table.DataTable(
                data=core_peripheral_data,
                columns=[{"name": c, "id": c} for c in ["Year", "Core conditions", "Peripheral conditions"]],
                page_action="none",
                style_table=table_style,
                style_cell=cell_style,
                style_header=header_style,
            ),
        ], className="border rounded p-4 mb-4 bg-white")
        aggregate_section = html.Div([
            html.H5("Aggregate results", className="mb-3"),
            table_config,
            necessity_scores_block,
            table_core_peripheral,
        ])
    # 2) Categorical analytics (expand/contract sections)
    analytics_sections = []
    configs_by_year, necessity_by_year, cases_by_year = _build_categorical_analytics_data(years_list)
    if configs_by_year and year_labels:
        table_style = {"overflowX": "visible", "width": "100%"}
        cell_style = {"textAlign": "left", "padding": "8px 10px", "whiteSpace": "normal", "wordBreak": "break-word"}
        header_style = {"fontWeight": "bold", "whiteSpace": "normal", "wordBreak": "break-word"}
        # (1) Solution Stability
        stab_series, stab_matches = solution_stability(configs_by_year, use_parsimonious=True)
        stab_table_data = [{"Year transition": f"{s['year_from']} → {s['year_to']}", "Stability": _fmt_metric(s.get("stability"))} for s in stab_series]
        stab_content = [
            html.P("Solution stability measures how similar the configuration recipes are from one year to the next. A stable system has similar pathways recurring; an evolving system shows changing recipes. The score is a coverage-weighted average of configuration similarities.", className="text-muted small mb-2"),
            html.P([html.Strong("Table 1 — Year-to-year stability:"), " Each row is one adjacent year pair. Stability = weighted average of best config-to-config similarities (0 = no similarity, 1 = identical)."], className="small mb-2"),
            dash_table.DataTable(data=stab_table_data, columns=[{"name": "Year transition", "id": "Year transition"}, {"name": "Stability", "id": "Stability"}], page_action="none", style_table=table_style, style_cell=cell_style, style_header=header_style),
        ]
        if stab_matches:
            stab_content.append(html.H6("Config–to–config best match (by year)", className="mt-3 mb-2"))
            stab_content.append(html.P([
                html.Strong("What this table shows: "),
                "For each configuration in a given year, we find the configuration in the next year that is most similar (same and absent conditions match). ",
                html.Strong("Config–to–config best match "),
                "= that most-similar configuration in the next year. ",
                html.Strong("Best_match_year "),
                "= the year (t+1) in which the best-matching configuration was found (i.e. the \"next\" year in the transition). ",
                "Similarity = Jaccard on signed condition sets (1 = identical recipe). Raw_coverage = that config's raw coverage in its year.",
            ], className="text-muted small mb-2"))
            stab_content.append(dash_table.DataTable(data=stab_matches[:50], columns=[{"name": c, "id": c} for c in ["Year", "Config", "Best_match_year", "Best_match", "Similarity", "Raw_coverage"]], page_action="none", style_table=table_style, style_cell=cell_style, style_header=header_style))
        analytics_sections.append(html.Details([
            html.Summary("(1) Solution Stability", style={"cursor": "pointer", "fontWeight": "bold"}),
            html.Div(stab_content, className="p-3 border-top"),
        ], className="border rounded p-2 mb-2"))
        # (2) Dominance Concentration
        conc_data = dominance_concentration(configs_by_year)
        conc_table_data = [{"Year": r["Year"], "Gini": _fmt_metric(r.get("Gini")), "HHI": _fmt_metric(r.get("HHI")), "Dominant share": _fmt_metric(r.get("Dominant_share"))} for r in conc_data]
        analytics_sections.append(html.Details([
            html.Summary("(2) Dominance Concentration", style={"cursor": "pointer", "fontWeight": "bold"}),
            html.Div([
                html.P("Dominance concentration measures whether explanatory power is concentrated in a few configurations or distributed across many (equifinality balance).", className="text-muted small mb-2"),
                html.P([html.Strong("How we compute the table: "), "For each year we take the ", html.Em("raw coverage"), " of each parsimonious solution configuration from the fsQCA output. We normalize these to shares: p_j = raw_coverage_j / Σ(raw_coverage), so the shares sum to 1. ", html.Strong("Gini"), " is computed from this distribution of shares as 0.5 × mean of |p_i − p_k| over all pairs, scaled so the result lies in [0, 1]. ", html.Strong("HHI"), " (Herfindahl–Hirschman Index) is the sum of squared shares: Σ p_j². Both use only the configuration-level raw coverage in that year; no case-level data."], className="small mb-2"),
                html.P([html.Strong("What this table shows: "), "One row per year. Each column is defined below."], className="small mb-2"),
                dash_table.DataTable(data=conc_table_data, columns=[{"name": c, "id": c} for c in ["Year", "Gini", "HHI", "Dominant share"]], page_action="none", style_table=table_style, style_cell=cell_style, style_header=header_style),
                html.Div([
                    html.P([html.Strong("Table footnote — column definitions:")], className="mb-1"),
                    html.Ul([
                        html.Li([html.Strong("Year: "), "Calendar or label of the run."]),
                        html.Li([html.Strong("Gini: "), "Concentration of raw coverage across configurations (0 = perfectly even; 1 = all coverage in one config). ", html.Em("High Gini = few pathways dominate; low Gini = many comparable pathways (equifinality).")]),
                        html.Li([html.Strong("HHI (Herfindahl–Hirschman Index): "), "Sum of squared shares. Closer to 1/n = even; closer to 1 = one config dominates. ", html.Em("High HHI = concentrated; low HHI = distributed.")]),
                        html.Li([html.Strong("Dominant share: "), "Largest single configuration's share of total raw coverage (max p_j)."]),
                    ], className="small text-muted mb-0"),
                ], className="mt-2 pt-2 border-top"),
            ], className="p-3 border-top"),
        ], className="border rounded p-2 mb-2"))
        # (3) Outcome-Threshold Necessity — one table per threshold; rows = predictors, columns = years
        thresholds = DEFAULT_OUTCOME_THRESHOLDS
        otn_by_threshold = {}  # threshold -> list of {Condition, year -> ConsNec}
        for year_key, cases_df, outcome_col, cond_list in cases_by_year:
            otn = outcome_threshold_necessity(cases_df, outcome_col, cond_list, thresholds)
            for r in otn:
                tau = r["Threshold"]
                if tau not in otn_by_threshold:
                    otn_by_threshold[tau] = {}
                key = r["Condition"]
                if key not in otn_by_threshold[tau]:
                    otn_by_threshold[tau][key] = {}
                otn_by_threshold[tau][key][year_key] = r.get("ConsNec")
        otn_content = [
            html.P([
                "Outcome-threshold necessity tests whether constraints become stronger for more extreme levels of the outcome. For each threshold τ we restrict to cases with outcome membership ≥ τ (fuzzy rescaling) and recompute necessity consistency. ",
                html.Strong("Rising ConsNec as τ increases "), "= that condition becomes more binding for high-outcome cases; flat or low = not a constraint even at extremes.",
            ], className="text-muted small mb-2"),
            html.P([html.Strong("What each table shows: "), "Rows = predictors (condition or ~condition). Columns = years (ConsNec). Mean, Median, Range, and Slope (first year → last year) summarize the gradient across years; slope tests whether necessity is tightening or relaxing over time."], className="small mb-3"),
        ]
        for tau in sorted(otn_by_threshold.keys()):
            preds = sorted(otn_by_threshold[tau].keys())
            rows = []
            for p in preds:
                by_yr = otn_by_threshold[tau][p]
                vals_ordered = [by_yr.get(yr) for yr in year_labels]
                vals_numeric = [float(x) for x in vals_ordered if x is not None and not (isinstance(x, float) and np.isnan(x))]
                row = {"Predictor": p}
                for yr in year_labels:
                    row[yr] = _fmt_metric(by_yr.get(yr))
                if vals_numeric:
                    row["Mean"] = _fmt_metric(float(np.mean(vals_numeric)))
                    row["Median"] = _fmt_metric(float(np.median(vals_numeric)))
                    row["Range"] = _fmt_metric(float(np.max(vals_numeric) - np.min(vals_numeric)))
                    if len(vals_ordered) >= 2 and vals_ordered[0] is not None and vals_ordered[-1] is not None:
                        slope = (float(vals_ordered[-1]) - float(vals_ordered[0])) / (len(vals_ordered) - 1)
                        row["Slope"] = _fmt_metric(slope)
                    else:
                        row["Slope"] = "—"
                else:
                    row["Mean"] = row["Median"] = row["Range"] = row["Slope"] = "—"
                rows.append(row)
            cols = [{"name": "Predictor", "id": "Predictor"}] + [{"name": str(yr), "id": str(yr)} for yr in year_labels] + [{"name": "Mean", "id": "Mean"}, {"name": "Median", "id": "Median"}, {"name": "Range", "id": "Range"}, {"name": "Slope", "id": "Slope"}]
            otn_content.append(html.H6(f"Outcome threshold τ = {tau}", className="mt-3 mb-2"))
            otn_content.append(dash_table.DataTable(data=rows, columns=cols, page_action="none", style_table=table_style, style_cell=cell_style, style_header=header_style))
        if not otn_by_threshold:
            otn_content.append(html.P("No data (load cases per year).", className="text-muted"))
        # Customizable plot: ConsNec over years by selected τ and variables
        preds_all = sorted(set().union(*(set(otn_by_threshold[tau].keys()) for tau in otn_by_threshold))) if otn_by_threshold else []
        tau_opts = [{"label": str(t), "value": t} for t in DEFAULT_OUTCOME_THRESHOLDS]
        var_opts = [{"label": p, "value": p} for p in preds_all]
        default_vars = preds_all[:6] if len(preds_all) > 6 else preds_all
        otn_content.append(html.Div([
            html.H6("Custom plot: necessity consistency over years", className="mt-4 mb-2"),
            html.P("Select one or more outcome thresholds (τ) and variables to see how ConsNec changes across years.", className="text-muted small mb-3"),
            dbc.Row([
                dbc.Col([
                    html.Label("Outcome thresholds τ", className="fw-bold small"),
                    dcc.Dropdown(id="otn-plot-tau", options=tau_opts, value=[0.5, 0.7, 0.9], multi=True, clearable=False, style={"minWidth": "200px"}),
                ], width=12, md=4),
                dbc.Col([
                    html.Label("Variables (predictors)", className="fw-bold small"),
                    dcc.Dropdown(id="otn-plot-variables", options=var_opts, value=default_vars, multi=True, clearable=False, style={"minWidth": "240px"}),
                ], width=12, md=4),
            ], className="mb-3 g-2"),
            dcc.Graph(id="otn-consistency-plot", config={"displayModeBar": True}),
        ], className="mt-4 p-3 border rounded bg-light"))
        analytics_sections.append(html.Details([
            html.Summary("(3) Outcome-Threshold Necessity", style={"cursor": "pointer", "fontWeight": "bold"}),
            html.Div(otn_content, className="p-3 border-top"),
        ], className="border rounded p-2 mb-2"))
        # (4) Substitution Mapping — top pairs, footnotes, compact presentation
        sub_all = []
        for year_key, configs in configs_by_year:
            if not configs:
                continue
            conds = sorted(set().union(*(set((c.get("term_par") or c.get("term_int") or {}).keys()) for c in configs)))
            if not conds:
                continue
            sub_rows = substitution_mapping(configs, conds)
            for r in sub_rows[:10]:
                sub_all.append({"Year": year_key, "Literal_A": r["Literal_A"], "Literal_B": r["Literal_B"], "substitution_score": r["substitution_score"], "prevalence_A": r.get("prevalence_A"), "prevalence_B": r.get("prevalence_B"), "cooccur": r["cooccur"]})
        sub_all.sort(key=lambda x: (-(x["substitution_score"] or 0), x["Year"]))
        sub_table_data = sub_all[:25]
        sub_cols = ["Year", "Literal_A", "Literal_B", "substitution_score", "prevalence_A", "prevalence_B", "cooccur"]
        sub_table_rows = [{"Year": r["Year"], "Literal_A": r["Literal_A"], "Literal_B": r["Literal_B"], "substitution_score": _fmt_metric(r.get("substitution_score")), "prevalence_A": _fmt_metric(r.get("prevalence_A")), "prevalence_B": _fmt_metric(r.get("prevalence_B")), "cooccur": _fmt_metric(r.get("cooccur"))} for r in sub_table_data]
        sub_table = dash_table.DataTable(data=sub_table_rows, columns=[{"name": c.replace("_", " ").title(), "id": c} for c in sub_cols], page_action="none", style_table=table_style, style_cell=cell_style, style_header=header_style) if sub_table_rows else html.P("No configs with multiple conditions.", className="text-muted")
        sub_footnote = html.Div([
            html.P(html.Strong("Table footnote — column definitions:"), className="mb-1"),
            html.Ul([
                html.Li([html.Strong("Year: "), "Year of the run."]),
                html.Li([html.Strong("Literal A / Literal B: "), "Signed predictor in the solution (e.g. +R&D = present, -RISK = absent)."]),
                html.Li([html.Strong("Substitution score: "), "1 − (observed co-occurrence ÷ expected). High = the two appear in different configurations more than expected (functional substitutes)."]),
                html.Li([html.Strong("Prevalence A / B: "), "Sum of raw coverage of configurations that contain that literal."]),
                html.Li([html.Strong("Cooccur: "), "Sum of raw coverage of configurations that contain both A and B."]),
            ], className="small text-muted mb-0"),
        ], className="mt-2 pt-2 border-top")
        analytics_sections.append(html.Details([
            html.Summary("(4) Substitution Mapping", style={"cursor": "pointer", "fontWeight": "bold"}),
            html.Div([
                html.P("Substitution means two predictors play similar roles in alternative pathways: they rarely co-occur in the same configuration but appear often in different ones (functional equivalence).", className="text-muted small mb-2"),
                html.P([html.Strong("What we did and where we started: "), "We start from the ", html.Em("parsimonious solution configurations"), " in each year (same configs used in the main results). Each configuration is represented as a set of signed literals: +X if the condition is present, -X if absent. For each year we take the list of configs and their ", html.Em("raw coverage"), ". From that we compute, for every pair of signed literals (A, B): ", html.Em("prevalence of A"), " = sum of raw coverage of configs that contain A; ", html.Em("prevalence of B"), " = same for B; ", html.Em("co-occurrence"), " = sum of raw coverage of configs that contain both A and B. Under statistical independence we would expect co-occurrence ≈ (prevalence_A × prevalence_B) / total_coverage. The ", html.Strong("substitution score"), " is 1 − (observed co-occurrence ÷ expected). A high score means the two literals appear together ", html.Em("less"), " than expected—they tend to appear in different configurations, so they act as substitutes."], className="small mb-2"),
                html.P([html.Strong("What the table shows: "), "Top 25 substituting pairs across all years, sorted by substitution score. Each row is one pair in one year: the two literals (A and B), their prevalence, how much they co-occur, and the substitution score. No case-level data is used; everything is derived from configuration composition and raw coverage."], className="small mb-2"),
                sub_table,
                sub_footnote,
            ], className="p-3 border-top"),
        ], className="border rounded p-2 mb-2"))
        # (7) Constraint Tightening/Relaxation — slider for necessity consistency threshold; table filled by callback
        cstr_def = [
            html.P("This tracks whether the system is becoming more constrained (harder for the outcome without certain prerequisites) or more flexible over time.", className="text-muted small mb-2"),
            html.P([html.Strong("What the table shows: "), "One row per year. ", html.Strong("NecessaryCount "), "= number of conditions (including ~condition) that meet the necessity consistency and coverage thresholds. ", html.Strong("ConstraintStrength "), "= mean of the top 3 necessity consistency values among those that meet the coverage floor. Tightening = these increase; relaxation = they decrease."], className="small mb-2"),
            html.P([html.Strong("How to interpret each column: "), "Below, what high and low values in each column mean."], className="small mb-1"),
            html.Ul([
                html.Li([html.Strong("NecessaryCount — "), "High number = many conditions (or their negations) qualify as necessary at the chosen threshold; the outcome is ", html.Em("more constrained"), " (fewer ways to achieve it without those prerequisites). Low number = fewer necessary conditions; the outcome is ", html.Em("more flexible"), " (achievable under more diverse circumstances). Zero = no condition meets both consistency and coverage at this threshold."]),
                html.Li([html.Strong("ConstraintStrength — "), "High value (close to 1) = the strongest necessary conditions are very consistent (almost always present when the outcome is present); binding is ", html.Em("tight"), ". Low value = even the top necessary conditions are less consistent; constraints are ", html.Em("weaker"), " or more context-dependent. Compare across years: rising strength = tightening; falling = relaxation."]),
            ], className="small text-muted mb-2"),
            html.P("Use the slider to change the necessity consistency threshold; the table updates to show how many conditions count as necessary at that level.", className="small mb-2"),
            html.Label("Necessity consistency threshold", className="form-label small fw-bold"),
            dcc.Slider(id="constraint-nec-threshold-slider", min=0.5, max=1, step=0.01, value=0.90, marks={0.5: "0.5", 0.7: "0.7", 0.9: "0.9", 1: "1"}, tooltip={"placement": "bottom"}),
            dcc.Loading(html.Div(id="constraint-tightening-table", className="mt-3"), type="circle", fullscreen=False),
        ]
        analytics_sections.append(html.Details([
            html.Summary("(7) Constraint Tightening / Relaxation", style={"cursor": "pointer", "fontWeight": "bold"}),
            html.Div(cstr_def, className="p-3 border-top"),
        ], className="border rounded p-2 mb-2"))
        # (6) Causal Phase Transitions — test each year-to-year boundary; show all boundaries + which are flagged
        conc_for_phase = dominance_concentration(configs_by_year)
        constraint_for_phase = constraint_tightening(necessity_by_year)
        stab_for_phase = solution_stability(configs_by_year)[0]
        transitions = causal_phase_transitions(stab_for_phase, conc_for_phase, constraint_for_phase, necessity_by_year)
        trans_content = [
            html.P(["A phase transition (regime shift) is a year-to-year breakpoint where the causal architecture reorganizes noticeably. We test ", html.Strong("every"), " adjacent year pair (e.g. 2016→2017, 2017→2018, …). For each boundary we compute changes in solution stability, dominance concentration, necessity count, and constraint strength. A year is flagged as a ", html.Strong("candidate transition"), " only if the stability change exceeds a threshold and at least one other indicator also changes strongly. If you see nothing below, no boundary met both criteria—all year-to-year changes were within the chosen cutoffs."], className="text-muted small mb-2"),
            html.P([html.Strong("What the lists show: "), "First list = candidate transition years (those that met the criteria). Second list = every year boundary we tested and the evidence we found (so you can see why some were not flagged)."], className="small mb-2"),
        ]
        trans_items = [html.Li([html.Strong(f"Candidate transition at {t['year']}"), ": ", ", ".join(t["evidence"]) or "—"]) for t in transitions if t.get("is_transition")]
        trans_content.append(html.H6("Candidate transition years", className="mt-3 mb-1"))
        trans_content.append(html.Ul(trans_items, className="mb-2") if trans_items else html.P("No candidate breakpoints detected.", className="text-muted mb-2"))
        trans_content.append(html.H6("All year boundaries tested", className="mt-2 mb-1"))
        all_boundaries = [html.Li([f"{t['year_prev']} → {t['year']}: ", ", ".join(t["evidence"]) if t["evidence"] else "no large changes", " (flagged)" if t.get("is_transition") else " (not flagged)"]) for t in transitions]
        trans_content.append(html.Ul(all_boundaries, className="small text-muted mb-0"))
        analytics_sections.append(html.Details([
            html.Summary("(6) Causal Phase Transitions", style={"cursor": "pointer", "fontWeight": "bold"}),
            html.Div(trans_content, className="p-3 border-top"),
        ], className="border rounded p-2 mb-2"))
    categorical_analytics_section = html.Div([
        html.H5("Categorical analytics", className="mb-3 mt-4"),
        html.P("Expand each section. These analytics use existing per-year solutions and necessity outputs; they do not change solution computation.", className="text-muted small mb-3"),
        *analytics_sections,
    ]) if analytics_sections else html.Div()
    # 3) Year-by-year results (collapsible blocks)
    per_year_blocks = []
    for y in years_list:
        year = y.get("year", "?")
        subdir = Path(y.get("run_dir", ""))
        if not subdir.exists():
            per_year_blocks.append(html.Details([
                html.Summary(f"▶ {year} Results", style={"cursor": "pointer", "fontWeight": "bold"}),
                html.Div(html.P("Run directory not found.", className="text-muted p-3"), className="border-top"),
            ], className="border rounded p-2 mb-2"))
            continue
        per_year_blocks.append(_render_year_results_block(subdir, str(year)))
    year_by_year_section = html.Div([
        html.H5("Year-by-year results", className="mb-3 mt-4"),
        html.P("Expand a year for Solution Table, Core vs Peripheral, Necessity Analysis, and Configurational Interpretation.", className="text-muted small mb-3"),
        *per_year_blocks,
    ])
    # 3) Cross-Year Interpretation Table
    cross_year_rows = _cross_year_interpretation(years_list, parent_dir)
    cross_year_table = html.Div()
    if cross_year_rows:
        cross_year_table = html.Div([
            html.H5("Cross-Year Interpretation", className="mb-3 mt-4"),
            html.P("Stable cores, emerging/disappearing predictors, and persistent necessary conditions across years.", className="text-muted small mb-2"),
            dash_table.DataTable(
                data=cross_year_rows,
                columns=[{"name": c, "id": c} for c in ["Role", "Description", "Predictors"]],
                page_action="none",
                style_table={"overflowX": "auto"},
                style_cell={"textAlign": "left", "padding": "8px 10px", "whiteSpace": "normal", "wordBreak": "break-word"},
            ),
        ], className="border rounded p-4 mb-4 bg-white")
    # Serializable years_list for constraint-threshold slider callback (run_dir as string)
    if year_labels and years_list:
        store_data = [{"year": str(y.get("year", "?")), "run_dir": str(Path(y.get("run_dir", "")))}
                      for y in years_list if Path(y.get("run_dir", "")).exists()]
    return html.Div([
        aggregate_section,
        categorical_analytics_section,
        year_by_year_section,
        cross_year_table,
    ]), store_data


@app.callback(
    Output("otn-consistency-plot", "figure"),
    [
        Input("otn-plot-tau", "value"),
        Input("otn-plot-variables", "value"),
        Input("categorical-analytics-data", "data"),
    ],
    [],
)
def update_otn_consistency_plot(selected_tau, selected_variables, store_data):
    """Build OTN plot: X = years, Y = ConsNec, one line per (variable, τ) for selected τ and variables."""
    if not HAS_PLOTLY or not store_data:
        return go.Figure()
    taus = selected_tau if selected_tau else [0.5, 0.7, 0.9]
    if not isinstance(taus, list):
        taus = [taus]
    vars_selected = selected_variables if selected_variables else []
    if not isinstance(vars_selected, list):
        vars_selected = [vars_selected]
    # Build (year, variable, tau, ConsNec) from each run
    years_ordered = []
    data_by_key = {}  # (variable, tau) -> list of (year_index, consnec)
    for i, item in enumerate(store_data):
        run_dir = Path(item.get("run_dir", ""))
        year_label = str(item.get("year", "?"))
        if not run_dir.exists():
            continue
        years_ordered.append(year_label)
        cases_df, _, _ = _load_cases_for_run(run_dir)
        if cases_df is None:
            continue
        sol_path = run_dir / "solutions.json"
        if not sol_path.exists():
            continue
        try:
            with open(sol_path, "r") as f:
                sol = json.load(f)
        except Exception:
            continue
        outcome = sol.get("outcome", "OUT")
        conditions = sol.get("conditions") or []
        if outcome not in cases_df.columns or not conditions:
            continue
        try:
            rows = outcome_threshold_necessity(cases_df, outcome, conditions, taus)
        except Exception:
            continue
        for r in rows:
            cond = r.get("Condition")
            tau = r.get("Threshold")
            if vars_selected and cond not in vars_selected:
                continue
            key = (cond, tau)
            if key not in data_by_key:
                data_by_key[key] = []
            data_by_key[key].append((i, r.get("ConsNec")))
    if not years_ordered or not data_by_key:
        return go.Figure()
    fig = go.Figure()
    for (cond, tau), points in sorted(data_by_key.items(), key=lambda x: (x[0][0], x[0][1])):
        points.sort(key=lambda p: p[0])
        xs = [years_ordered[p[0]] for p in points]
        ys = [p[1] for p in points]
        fig.add_trace(go.Scatter(
            x=xs,
            y=ys,
            mode="lines+markers",
            name=f"{cond} (τ={tau})",
        ))
    fig.update_layout(
        title="Necessity consistency over years by outcome threshold (τ)",
        xaxis_title="Year",
        yaxis_title="Consistency_Nec",
        yaxis_range=[0, 1.05],
        legend_title="Variable (τ)",
        margin=dict(l=60, r=40, t=50, b=60),
        height=450,
        xaxis={"categoryorder": "array", "categoryarray": years_ordered},
    )
    return fig


@app.callback(
    Output("constraint-tightening-table", "children"),
    [Input("constraint-nec-threshold-slider", "value"), Input("categorical-analytics-data", "data")],
    [],
)
def update_constraint_tightening_table(nec_th, store_data):
    """When user changes the necessity consistency threshold slider or when categorical data loads, recompute and display the (7) table."""
    if not store_data or nec_th is None:
        return dash.no_update
    try:
        years_list = [{"year": y["year"], "run_dir": Path(y["run_dir"])} for y in store_data]
        _, necessity_by_year, _ = _build_categorical_analytics_data(years_list)
        constraint_data = constraint_tightening(necessity_by_year, nec_cons_th=float(nec_th), nec_cov_th=0.10)
    except Exception:
        return html.P("Could not recompute constraint table.", className="text-warning")
    table_style = {"overflowX": "visible", "width": "100%"}
    cell_style = {"textAlign": "left", "padding": "8px 10px", "whiteSpace": "normal", "wordBreak": "break-word"}
    header_style = {"fontWeight": "bold", "whiteSpace": "normal", "wordBreak": "break-word"}
    cstr_table_data = [{"Year": r["Year"], "NecessaryCount": r["NecessaryCount"], "ConstraintStrength": _fmt_metric(r.get("ConstraintStrength"))} for r in constraint_data]
    return dash_table.DataTable(data=cstr_table_data, columns=[{"name": c, "id": c} for c in ["Year", "NecessaryCount", "ConstraintStrength"]], page_action="none", style_table=table_style, style_cell=cell_style, style_header=header_style)


@app.callback(
    [Output('results-tables', 'children'), Output('categorical-analytics-data', 'data')],
    [Input('url', 'pathname'), Input('btn-load-results', 'n_clicks')],
    [State('current-run-id', 'data')],
)
def display_results_tables(pathname, _n_clicks, run_id):
    if pathname not in ("/results", "/categorical") or not run_id:
        return (dash.no_update if pathname not in ("/results", "/categorical") else "", None)
    run_dir = _resolve_run_dir(run_id)
    if run_dir is None:
        return "", None
    # Categorical batch: two-fold layout (aggregate + per-year expandable)
    long_result = _build_categorical_results_tables(run_dir)
    if long_result is not None:
        long_tables, store_data = long_result
        return long_tables, store_data
    # Single run (cross-sectional): four sections A–D, then truth table
    children = []
    solutions_path = run_dir / "solutions.json"
    has_any_terms = False
    if solutions_path.exists():
        with open(solutions_path, "r") as f:
            sol = json.load(f)
        par = sol.get("parsimonious") or {}
        has_any_terms = bool(par.get("terms"))
        conditions = sol.get("conditions") or []
        outcome = sol.get("outcome", "OUT")
        children.append(_section_a_solution_table(sol))
        block_b, _ = _section_b_core_peripheral(sol, conditions)
        children.append(block_b)
        cases_df, _, _ = _load_cases_for_run(run_dir)
        spec = {}
        if (run_dir / "spec.json").exists():
            try:
                with open(run_dir / "spec.json", "r", encoding="utf-8") as f:
                    spec = json.load(f)
            except Exception:
                pass
        children.append(_section_c_necessity_analysis(run_dir, cases_df, outcome, conditions, spec))
        cp_list = _core_peripheral_from_solutions(sol, conditions)
        children.append(_section_d_configurational_interpretation(cp_list, conditions))
        if not has_any_terms:
            diag = _read_diagnostics(run_dir)
            err_parts = []
            if diag["out_counts"] is not None:
                c = diag["out_counts"]
                n1 = c.get("1", 0)
                err_parts.append(html.P(
                    f"Truth table OUT counts: 1 = {n1}, 0 = {c.get('0', 0)}, ? = {c.get('?', 0)}, C = {c.get('C', 0)}.",
                    className="mb-2"
                ))
                if n1 == 0:
                    err_parts.append(html.P(
                        "Minimization needs at least one row with OUT=1 (positive outcome).",
                        className="mb-2"
                    ))
            for msg in diag["errors"]:
                err_parts.append(html.P([html.Strong("R error: "), msg], className="text-danger mb-2"))
            if diag.get("hint"):
                err_parts.append(html.P([html.Strong("Hint: "), diag["hint"]], className="text-info mb-2"))
            if diag["log_tail"]:
                err_parts.append(html.Details([
                    html.Summary("Show R log (last lines)", className="cursor-pointer"),
                    html.Pre(diag["log_tail"], className="bg-light p-3 small overflow-auto", style={"maxHeight": "200px"})
                ], className="mb-3"))
            if err_parts:
                children.insert(0, html.Div([
                    html.H5("Why no configurations?", className="text-warning mt-4 mb-2"),
                    html.Div(err_parts, className="border border-warning rounded p-3 mb-4")
                ]))
    else:
        children.append(html.P("Solution tables not available (solutions.json missing). Run analysis with current engine.", className="text-muted"))
    tt_path = run_dir / "truth_table.csv"
    if tt_path.exists():
        try:
            df = pd.read_csv(tt_path)
            df.insert(0, "Index", range(1, len(df) + 1))
            out_col = None
            for c in df.columns:
                if c.upper() == "OUT":
                    out_col = c
                    break
            style_tt = []
            if out_col is not None:
                for i in range(len(df)):
                    val = df.iloc[i][out_col]
                    if val == 1 or (isinstance(val, str) and val.strip() == "1"):
                        style_tt.append({"if": {"row_index": i}, "fontWeight": "bold"})
            children.append(html.Div([
                html.H5("Truth table", className="mt-4 mb-2"),
                html.P("Rows in bold match your parameters (OUT = 1).", className="text-muted small mb-2"),
                dash_table.DataTable(
                    data=df.to_dict("records"),
                    columns=[{"name": i, "id": i} for i in df.columns],
                    page_action="none",
                    virtualization=False,
                    style_table={"overflowX": "auto"},
                    style_cell={"textAlign": "left", "padding": "6px 8px"},
                    style_data_conditional=style_tt,
                )
            ], className="mb-4"))
        except Exception:
            pass
    return html.Div(children), None


@app.callback(
    Output('raw-r-output', 'children'),
    [Input('url', 'pathname'), Input('btn-load-results', 'n_clicks')],
    [State('current-run-id', 'data')]
)
def fill_raw_r_output(pathname, _n_clicks, run_id):
    """Populate validation section with run directory files (spec, CSVs, log)."""
    if pathname not in ("/results", "/categorical") or not run_id:
        return dash.no_update if pathname not in ("/results", "/categorical") else ""
    run_dir = _resolve_run_dir(run_id)
    if run_dir is None:
        return ""
    # Cross-sectional: only spec + log so solution tables are not duplicated
    cross_sectional = not _is_categorical_parent_run(run_dir)
    return _render_raw_r_output(run_dir, cross_sectional=cross_sectional)


@app.callback(
    Output("results-export-download", "data"),
    Input("btn-export-results-html", "n_clicks"),
    State("current-run-id", "data"),
    prevent_initial_call=True,
)
def export_results_html(n_clicks, run_id):
    """Build standalone HTML of results and trigger download. Viewable offline with all sections expandable."""
    if not n_clicks or not run_id:
        return dash.no_update
    run_dir = _resolve_run_dir(run_id)
    if run_dir is None:
        return dash.no_update
    html_str = _build_results_export_html(run_dir)
    if not html_str:
        return dash.no_update
    return dict(content=html_str, filename="fsQCA_results.html")


if __name__ == '__main__':
    import threading
    import webbrowser
    import time
    import urllib.request

    def open_browser_when_ready():
        """Open browser only after the server is actually accepting connections."""
        for _ in range(120):  # Poll for up to 60 seconds
            time.sleep(0.5)
            try:
                urllib.request.urlopen('http://127.0.0.1:8050/', timeout=2)
                webbrowser.open('http://localhost:8050/')
                return
            except Exception:
                pass

    thread = threading.Thread(target=open_browser_when_ready, daemon=True)
    thread.start()
    # use_reloader=False avoids double startup and makes "ready" time predictable
    app.run(debug=True, port=8050, host='127.0.0.1', use_reloader=False)
