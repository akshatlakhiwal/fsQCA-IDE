"""
Aggregate / multi-slice analytics (e.g. by time period, region, wave) computed from per-slice
solutions and necessity outputs. The categorical dimension is user-defined (often year, but not limited to time).
Does NOT change solution computation. Uses existing configs (term_int, term_par), raw/unique coverage,
consistency, and per-slice necessity (ConsNec/CovNec).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from .solution_analysis import parse_term_to_dict

# Default thresholds (configurable by caller)
DEFAULT_NEC_CONS = 0.90
DEFAULT_NEC_COV = 0.10
DEFAULT_OUTCOME_THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9]
# Phase transition detection
STABILITY_DELTA_THRESHOLD = 0.25
CONCENTRATION_DELTA_THRESHOLD = 0.15
# Constraint strength: top K necessity consistencies
CONSTRAINT_TOP_K = 3


def _signed_set(term_dict: Dict[str, Optional[int]]) -> set:
    """From term dict (cond -> 1, 0, None), return set of +cond and -cond for active only."""
    s = set()
    for c, v in term_dict.items():
        if v == 1:
            s.add(("+", c))
        elif v == 0:
            s.add(("-", c))
    return s


def _jaccard_signed(sa: set, sb: set) -> float:
    """Jaccard similarity of two signed sets. 1 = identical."""
    if not sa and not sb:
        return 1.0
    inter = len(sa & sb)
    union = len(sa | sb)
    return inter / union if union else 0.0


def solution_stability(
    configs_by_year: List[Tuple[str, List[Dict[str, Any]]]],
    use_parsimonious: bool = True,
) -> Tuple[List[Dict[str, Any]], Optional[List[Dict[str, Any]]]]:
    """
    (1) Solution Stability. Compare configurations slice-to-slice by similarity of signed condition sets.
    configs_by_year: list of (slice_label, configs). Each config: id, term_par, term_int, raw_coverage, ...
    Returns (stability_timeseries, optional match_table).
    """
    term_key = "term_par" if use_parsimonious else "term_int"
    series = []
    match_rows = []
    for k in range(len(configs_by_year) - 1):
        year_t, configs_t = configs_by_year[k]
        year_t1, configs_t1 = configs_by_year[k + 1]
        if not configs_t or not configs_t1:
            series.append({"year_from": year_t, "year_to": year_t1, "stability": None})
            continue
        sets_t = [_signed_set(c.get(term_key) or {}) for c in configs_t]
        sets_t1 = [_signed_set(c.get(term_key) or {}) for c in configs_t1]
        total_cov = sum(c.get("raw_coverage") or 0 for c in configs_t)
        if total_cov <= 0:
            series.append({"year_from": year_t, "year_to": year_t1, "stability": None})
            continue
        weighted_sim = 0.0
        for j, c in enumerate(configs_t):
            best = 0.0
            best_idx = -1
            for j1, s1 in enumerate(sets_t1):
                sim = _jaccard_signed(sets_t[j], s1)
                if sim > best:
                    best = sim
                    best_idx = j1
            raw_cov = c.get("raw_coverage") or 0
            weighted_sim += raw_cov * best
            match_config = configs_t1[best_idx] if best_idx >= 0 else {}
            match_rows.append({
                "Year": year_t,
                "Config": c.get("id", ""),
                "Best_match_year": year_t1,
                "Best_match": match_config.get("id", ""),
                "Similarity": round(best, 4),
                "Raw_coverage": raw_cov,
            })
        stability = weighted_sim / total_cov
        series.append({"year_from": year_t, "year_to": year_t1, "stability": round(stability, 4)})
    return series, match_rows if match_rows else None


def dominance_concentration(
    configs_by_year: List[Tuple[str, List[Dict[str, Any]]]],
) -> List[Dict[str, Any]]:
    """
    (2) Dominance Concentration. Per-slice distribution of raw coverage: Gini and optional HHI / dominant share.
    """
    out = []
    for year_label, configs in configs_by_year:
        if not configs:
            out.append({"Year": year_label, "Gini": None, "HHI": None, "Dominant_share": None})
            continue
        raw = np.array([float(c.get("raw_coverage") or 0) for c in configs])
        total = raw.sum()
        if total <= 0:
            out.append({"Year": year_label, "Gini": None, "HHI": None, "Dominant_share": None})
            continue
        p = raw / total
        # Gini: 0.5 * mean(|p_i - p_k|) / mean(p); mean(p)=1/n for probability vector
        n = len(p)
        gini = 0.5 * np.mean(np.abs(p[:, None] - p[None, :])) / (1.0 / n) if n else 0.0
        hhi = float(np.sum(p ** 2))
        dom = float(np.max(p))
        out.append({"Year": year_label, "Gini": round(gini, 4), "HHI": round(hhi, 4), "Dominant_share": round(dom, 4)})
    return out


def outcome_threshold_necessity(
    cases_df: pd.DataFrame,
    outcome_col: str,
    conditions: List[str],
    thresholds: List[float],
) -> List[Dict[str, Any]]:
    """
    (3) Outcome-Threshold Necessity. For each threshold τ, Y^(τ)_i = max(0, (Y_i - τ)/(1-τ)); then ConsNec/CovNec.
    Returns list of {condition, threshold, ConsNec, CovNec} for condition and ~condition.
    """
    if outcome_col not in cases_df.columns:
        return []
    y = cases_df[outcome_col].astype(float).values
    out = []
    for tau in thresholds:
        if tau >= 1.0:
            continue
        y_tau = np.maximum(0.0, (y - tau) / (1.0 - tau))
        sum_y_tau = y_tau.sum()
        if sum_y_tau <= 0:
            continue
        for c in conditions:
            if c not in cases_df.columns:
                continue
            x = cases_df[c].astype(float).values
            nx = 1.0 - x
            s_xy = np.minimum(x, y_tau).sum()
            s_ny = np.minimum(nx, y_tau).sum()
            sum_x = x.sum()
            sum_nx = nx.sum()
            cons_c = s_xy / sum_y_tau if sum_y_tau else 0.0
            cov_c = s_xy / sum_x if sum_x > 0 else 0.0
            cons_n = s_ny / sum_y_tau if sum_y_tau else 0.0
            cov_n = s_ny / sum_nx if sum_nx > 0 else 0.0
            out.append({"Condition": c, "Threshold": tau, "ConsNec": round(cons_c, 4), "CovNec": round(cov_c, 4)})
            out.append({"Condition": f"~{c}", "Threshold": tau, "ConsNec": round(cons_n, 4), "CovNec": round(cov_n, 4)})
    return out


def substitution_mapping(
    configs: List[Dict[str, Any]],
    conditions: List[str],
    raw_coverage_key: str = "raw_coverage",
) -> List[Dict[str, Any]]:
    """
    (4) Substitution Mapping. For one slice: signed literals (+c, -c), prevalence and cooccurrence, substitution score.
    configs: list of {term_par or term_int, raw_coverage}. Uses signed set from term_par (or term_int).
    Returns list of {Literal_A, Literal_B, prevalence_A, prevalence_B, cooccur, expected_cooccur, substitution_score}.
    """
    eps = 1e-9
    term_dicts = [c.get("term_par") or c.get("term_int") or {} for c in configs]
    sets_list = [_signed_set(d) for d in term_dicts]
    total_cov = sum(float(c.get(raw_coverage_key) or 0) for c in configs)
    if total_cov <= 0:
        return []
    # All signed literals that appear
    literals = set()
    for s in sets_list:
        literals |= s
    literals = sorted(literals, key=lambda x: (x[0], x[1]))
    # prevalence for each literal
    prev = {}
    for lit in literals:
        prev[lit] = sum(
            float(configs[j].get(raw_coverage_key) or 0)
            for j in range(len(configs)) if lit in sets_list[j]
        )
    # pairs: substitution score
    rows = []
    for i, lit_a in enumerate(literals):
        for lit_b in literals[i + 1:]:  # avoid duplicate and self
            cooccur = sum(
                float(configs[j].get(raw_coverage_key) or 0)
                for j in range(len(configs))
                if lit_a in sets_list[j] and lit_b in sets_list[j]
            )
            exp = (prev[lit_a] * prev[lit_b]) / (total_cov + eps)
            sub = 1.0 - (cooccur / (exp + eps))
            sub = max(0.0, min(1.0, sub))
            label_a = f"{lit_a[0]}{lit_a[1]}"
            label_b = f"{lit_b[0]}{lit_b[1]}"
            rows.append({
                "Literal_A": label_a,
                "Literal_B": label_b,
                "prevalence_A": round(prev[lit_a], 4),
                "prevalence_B": round(prev[lit_b], 4),
                "cooccur": round(cooccur, 4),
                "expected_cooccur": round(exp, 4),
                "substitution_score": round(sub, 4),
            })
    rows.sort(key=lambda r: -r["substitution_score"])
    return rows


def pathway_fragility(
    cases_df: pd.DataFrame,
    outcome_col: str,
    conditions: List[str],
    configs: List[Dict[str, Any]],
    term_key: str = "term_int",
    eps: float = 1e-9,
) -> List[Dict[str, Any]]:
    """
    (5) Pathway Fragility. Per configuration, leave-one-condition-out: baseline vs reduced coverage; fragility score.
    configs: list of {id, term_int, raw_coverage, ...}. Uses intermediate term for active conditions.
    Returns rows: Config, Condition_dropped, Coverage_baseline, Coverage_reduced, Coverage_drop, Fragility_score.
    """
    if outcome_col not in cases_df.columns:
        return []
    y = cases_df[outcome_col].astype(float).values
    n_cases = len(y)
    sum_y = y.sum()
    if sum_y <= 0:
        return []
    rows = []
    for cfg in configs:
        term_d = cfg.get(term_key) or {}
        if not term_d:
            continue
        active = [c for c in conditions if term_d.get(c) is not None]
        if not active:
            continue
        # Baseline membership M_ij (min t-norm over active literals)
        x_cols = {c: cases_df[c].astype(float).values for c in active if c in cases_df.columns}
        if len(x_cols) != len(active):
            continue
        m_baseline = np.ones(n_cases)
        for c in active:
            x = x_cols[c]
            m_baseline = np.minimum(m_baseline, x if term_d[c] == 1 else (1.0 - x))
        sum_m = m_baseline.sum()
        if sum_m <= 0:
            cov_baseline = 0.0
        else:
            cov_baseline = np.minimum(m_baseline, y).sum() / sum_y
        for drop_c in active:
            reduced_active = [c for c in active if c != drop_c]
            m_reduced = np.ones(n_cases)
            for c in reduced_active:
                x = x_cols[c]
                m_reduced = np.minimum(m_reduced, x if term_d[c] == 1 else (1.0 - x))
            sum_m_r = m_reduced.sum()
            if sum_m_r <= 0:
                cov_reduced = 0.0
            else:
                cov_reduced = np.minimum(m_reduced, y).sum() / sum_y
            drop = cov_baseline - cov_reduced
            fragility = drop / (cov_baseline + eps)
            rows.append({
                "Config": cfg.get("id", ""),
                "Condition_dropped": drop_c,
                "Coverage_baseline": round(cov_baseline, 4),
                "Coverage_reduced": round(cov_reduced, 4),
                "Coverage_drop": round(drop, 4),
                "Fragility_score": round(fragility, 4),
            })
    return rows


def constraint_tightening(
    necessity_by_year: List[Tuple[str, List[Dict[str, Any]]]],
    nec_cons_th: float = DEFAULT_NEC_CONS,
    nec_cov_th: float = DEFAULT_NEC_COV,
    top_k: int = CONSTRAINT_TOP_K,
) -> List[Dict[str, Any]]:
    """
    (7) Constraint Tightening/Relaxation. Per slice: NecessaryCount, ConstraintStrength (mean of top K ConsNec among
    conditions meeting coverage floor).
    necessity_by_year: list of (slice_label, list of {Condition, ConsNec, CovNec}).
    """
    out = []
    for year_label, nec_list in necessity_by_year:
        necessary = [
            r for r in nec_list
            if (r.get("ConsNec") or 0) >= nec_cons_th and (r.get("CovNec") or 0) >= nec_cov_th
        ]
        necessary_cons = sorted([r["ConsNec"] for r in necessary], reverse=True)
        strength = np.mean(necessary_cons[:top_k]) if necessary_cons else None
        out.append({
            "Year": year_label,
            "NecessaryCount": len(necessary),
            "ConstraintStrength": round(strength, 4) if strength is not None else None,
        })
    return out


def causal_phase_transitions(
    stability_series: List[Dict[str, Any]],
    concentration_by_year: List[Dict[str, Any]],
    constraint_by_year: List[Dict[str, Any]],
    necessity_by_year: List[Tuple[str, List[Dict[str, Any]]]],
    nec_cons_th: float = DEFAULT_NEC_CONS,
    nec_cov_th: float = DEFAULT_NEC_COV,
    stability_delta_th: float = STABILITY_DELTA_THRESHOLD,
    concentration_delta_th: float = CONCENTRATION_DELTA_THRESHOLD,
) -> List[Dict[str, Any]]:
    """
    (6) Causal Phase Transitions. Detect slice-to-slice breakpoints: large |Δstability| and (|Δconcentration| or
    necessity change). Returns list of {year, year_prev, evidence_list, is_transition}.
    """
    years_ordered = [r["Year"] for r in concentration_by_year]
    if not years_ordered:
        return []
    # stability_series: [{year_from, year_to, stability}]. Key by (year_from, year_to).
    stability_pair = {}
    for s in stability_series:
        y_from, y_to = s.get("year_from"), s.get("year_to")
        if y_from is not None and y_to is not None:
            stability_pair[(y_from, y_to)] = s.get("stability")
    conc_map = {r["Year"]: r.get("Gini") for r in concentration_by_year}
    constraint_map = {r["Year"]: r.get("ConstraintStrength") for r in constraint_by_year}
    nec_count_map = {}
    for year_label, nec_list in necessity_by_year:
        necessary = [
            r for r in nec_list
            if (r.get("ConsNec") or 0) >= nec_cons_th and (r.get("CovNec") or 0) >= nec_cov_th
        ]
        nec_count_map[year_label] = len(necessary)

    transitions = []
    for i in range(1, len(years_ordered)):
        y_curr = years_ordered[i]
        y_prev = years_ordered[i - 1]
        y_prev2 = years_ordered[i - 2] if i >= 2 else None
        evidence = []
        # Delta stability: stability(y_prev→y_curr) - stability(y_prev2→y_prev)
        stab_into_curr = stability_pair.get((y_prev, y_curr))
        stab_into_prev = stability_pair.get((y_prev2, y_prev)) if y_prev2 is not None else None
        if stab_into_curr is not None and stab_into_prev is not None:
            delta_s = stab_into_curr - stab_into_prev
            if abs(delta_s) > stability_delta_th:
                evidence.append(f"stability change {delta_s:+.2f}")
        # Delta concentration
        g_prev = conc_map.get(y_prev)
        g_curr = conc_map.get(y_curr)
        if g_prev is not None and g_curr is not None:
            delta_c = g_curr - g_prev
            if abs(delta_c) > concentration_delta_th:
                evidence.append(f"concentration (Gini) change {delta_c:+.2f}")
        # Necessity count change
        n_prev = nec_count_map.get(y_prev, 0)
        n_curr = nec_count_map.get(y_curr, 0)
        if n_prev != n_curr:
            evidence.append(f"necessary conditions count {n_prev} → {n_curr}")
        # Delta constraint strength
        str_prev = constraint_map.get(y_prev)
        str_curr = constraint_map.get(y_curr)
        if str_prev is not None and str_curr is not None:
            delta_str = str_curr - str_prev
            if abs(delta_str) > 0.1:
                evidence.append(f"constraint strength {delta_str:+.2f}")

        is_trans = False
        if evidence:
            has_stability = any("stability" in e for e in evidence)
            has_other = any("stability" not in e for e in evidence)
            is_trans = (has_stability and has_other) or (len(evidence) >= 2)
        transitions.append({
            "year": y_curr,
            "year_prev": y_prev,
            "evidence": evidence,
            "is_transition": is_trans,
        })
    return transitions


def build_per_year_configs(
    year_label: str,
    sol: dict,
    conditions: List[str],
) -> List[Dict[str, Any]]:
    """
    Build config list for one slice from solutions.json: id, term_par, term_int, raw_coverage, unique_coverage, consistency.
    One config per parsimonious term; term_int from matched intermediate or same as term_par.
    """
    par = sol.get("parsimonious") or {}
    inter = sol.get("intermediate") or {}
    par_terms = [t.get("term", "") for t in (par.get("terms") or []) if t.get("term")]
    inter_terms = [t.get("term", "") for t in (inter.get("terms") or []) if t.get("term")]
    par_dicts = [parse_term_to_dict(t, conditions) for t in par_terms]
    inter_dicts = [parse_term_to_dict(t, conditions) for t in inter_terms]
    # par_idx -> inter_idx (best match per parsimonious term)
    from .solution_analysis import match_terms
    mapping = match_terms(inter_dicts, par_dicts)  # (inter_idx, par_idx) per inter
    par_to_inter = {}
    for int_idx, par_idx in enumerate(mapping):
        if par_idx is not None:
            par_to_inter[par_idx] = int_idx
    configs = []
    for i, t in enumerate(par.get("terms") or []):
        term_str = t.get("term", "")
        term_par = parse_term_to_dict(term_str, conditions) if term_str else {}
        int_idx = par_to_inter.get(i)
        term_int = inter_dicts[int_idx] if int_idx is not None and int_idx < len(inter_dicts) else term_par
        configs.append({
            "id": f"C{i+1}",
            "term_str": term_str,
            "term_par": term_par,
            "term_int": term_int,
            "raw_coverage": t.get("raw_coverage"),
            "unique_coverage": t.get("unique_coverage"),
            "consistency": t.get("consistency"),
        })
    return configs
