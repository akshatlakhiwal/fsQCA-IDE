"""
Core/peripheral conditions (parsimonious vs intermediate) and necessity analysis for fsQCA.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

# Default match similarity threshold for intermediate–parsimonious term matching
DEFAULT_MATCH_SIMILARITY = 0.5

# Default necessity thresholds
DEFAULT_NEC_CONSISTENCY = 0.90
DEFAULT_NEC_COVERAGE = 0.10


def parse_term_to_dict(term_str: str, conditions: List[str]) -> Dict[str, Optional[int]]:
    """
    Parse a solution term string (e.g. 'A*~B*C') into a dict mapping each condition to 1 (present), 0 (absent), or None (not in term).

    Handles typical QCA notation: C, ~C, c, etc. Condition names are matched case-sensitively against the provided list.
    """
    if not term_str or not conditions:
        return {c: None for c in conditions}
    # Split on * and normalize tokens (strip, keep ~ for absent)
    tokens = [t.strip() for t in str(term_str).split("*") if t.strip()]
    out: Dict[str, Optional[int]] = {}
    condition_set = set(conditions)
    for c in conditions:
        out[c] = None
    for tok in tokens:
        negated = tok.startswith("~")
        name = tok[1:].strip() if negated else tok
        if name in condition_set:
            out[name] = 0 if negated else 1
    return out


def _term_similarity(term_int: Dict[str, Optional[int]], term_par: Dict[str, Optional[int]]) -> float:
    """
    Jaccard-like similarity: count of conditions where both specify the same direction (1 or 0)
    divided by count of conditions specified in either term.
    """
    same = 0
    either = 0
    for c in term_int:
        vi = term_int.get(c)
        vp = term_par.get(c)
        if vi is not None or vp is not None:
            either += 1
            if vi is not None and vp is not None and vi == vp:
                same += 1
    if either == 0:
        return 1.0
    return same / either


def match_terms(
    intermediate_terms: List[Dict[str, Optional[int]]],
    parsimonious_terms: List[Dict[str, Optional[int]]],
    min_similarity: float = DEFAULT_MATCH_SIMILARITY,
) -> List[Tuple[int, Optional[int]]]:
    """
    Match each intermediate solution term to a parsimonious term (or mark unmatched).

    Returns a list of (intermediate_index, parsimonious_index or None).
    Greedy: for each intermediate term, pick the best parsimonious term with similarity >= min_similarity
    that hasn't been taken yet.
    """
    n_int = len(intermediate_terms)
    n_par = len(parsimonious_terms)
    used_par: set[int] = set()
    mapping: List[Tuple[int, Optional[int]]] = []
    for i in range(n_int):
        best_j: Optional[int] = None
        best_sim = min_similarity
        for j in range(n_par):
            if j in used_par:
                continue
            sim = _term_similarity(intermediate_terms[i], parsimonious_terms[j])
            if sim >= best_sim:
                best_sim = sim
                best_j = j
        if best_j is not None:
            used_par.add(best_j)
        mapping.append((i, best_j))
    return mapping


def compute_core_peripheral(
    term_int: Dict[str, Optional[int]],
    term_par: Dict[str, Optional[int]],
) -> Dict[str, List[str]]:
    """
    For one configuration (intermediate term matched to parsimonious term), classify conditions as core or peripheral.

    - Core: condition appears in both with the same direction (1 or 0).
    - Peripheral: condition appears in intermediate (1 or 0) but in parsimonious is None (eliminated).
    - Not included: condition is None in intermediate.

    Returns {"core": [list of condition names with direction, e.g. "C" or "~C"], "peripheral": [...]}.
    """
    core: List[str] = []
    peripheral: List[str] = []
    for c in term_int:
        vi = term_int.get(c)
        vp = term_par.get(c)
        if vi is None:
            continue
        label = f"~{c}" if vi == 0 else c
        if vp is not None and vp == vi:
            core.append(label)
        elif vp is None:
            peripheral.append(label)
    return {"core": core, "peripheral": peripheral}


def compute_necessity(
    cases_df: pd.DataFrame,
    outcome_col: str,
    conditions: List[str],
    threshold_cons: float = DEFAULT_NEC_CONSISTENCY,
    threshold_cov: float = DEFAULT_NEC_COVERAGE,
) -> pd.DataFrame:
    """
    Necessity analysis: for each condition C and ~C, compute necessity consistency and coverage.

    Necessity consistency: Cons_Nec(X<=Y) = sum_i min(X_i, Y_i) / sum_i Y_i
    Necessity coverage:   Cov_Nec(X<=Y) = sum_i min(X_i, Y_i) / sum_i X_i

    A condition is flagged as necessary if Cons_Nec >= threshold_cons and Cov_Nec >= threshold_cov.

    Returns a DataFrame with columns: Condition, ConsNec, CovNec, Necessary (Yes/No), sorted by ConsNec descending.
    """
    if outcome_col not in cases_df.columns:
        return pd.DataFrame(columns=["Condition", "ConsNec", "CovNec", "Necessary"])
    y = cases_df[outcome_col].astype(float)
    sum_y = y.sum()
    if sum_y <= 0:
        return pd.DataFrame(columns=["Condition", "ConsNec", "CovNec", "Necessary"])

    rows: List[Dict[str, Any]] = []
    y_arr = y.values
    for c in conditions:
        if c not in cases_df.columns:
            continue
        x = cases_df[c].astype(float)
        x_arr = x.values
        nx_arr = 1.0 - x_arr
        sum_x = float(x.sum())
        # C necessary for Y: Cons = sum(min(X,Y))/sum(Y), Cov = sum(min(X,Y))/sum(X)
        s_xy = sum(min(a, b) for a, b in zip(x_arr, y_arr))
        cons_c = s_xy / sum_y if sum_y else 0.0
        cov_c = s_xy / sum_x if sum_x > 0 else 0.0
        necessary_c = cons_c >= threshold_cons and cov_c >= threshold_cov
        rows.append({
            "Condition": c,
            "ConsNec": round(cons_c, 4),
            "CovNec": round(cov_c, 4),
            "Necessary": "Yes" if necessary_c else "No",
        })
        # ~C necessary for Y
        sum_nx = float((1 - x).sum())
        s_ny = sum(min(a, b) for a, b in zip(nx_arr, y_arr))
        cons_n = s_ny / sum_y if sum_y else 0.0
        cov_n = s_ny / sum_nx if sum_nx > 0 else 0.0
        necessary_n = cons_n >= threshold_cons and cov_n >= threshold_cov
        rows.append({
            "Condition": f"~{c}",
            "ConsNec": round(cons_n, 4),
            "CovNec": round(cov_n, 4),
            "Necessary": "Yes" if necessary_n else "No",
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values("ConsNec", ascending=False).reset_index(drop=True)
    return df


def compute_necessity_with_checks(
    cases_df: pd.DataFrame,
    outcome_col: str,
    conditions: List[str],
    threshold_cons: float = DEFAULT_NEC_CONSISTENCY,
    threshold_cov: float = DEFAULT_NEC_COVERAGE,
    ceiling_tolerance: float = 0.1,
    ceiling_violation_pct_max: float = 5.0,
    contradictory_cons_min: float = 0.85,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Necessity analysis with mandatory sanity checks. Returns (dataframe, list of warning strings).

    DataFrame columns: Condition, ConsNec, CovNec, Necessary? (TRUE/FALSE), sorted by ConsNec descending.

    Sanity checks:
    1) Ceiling violation: Y > X by more than ceiling_tolerance (default 0.1). If violation rate > ceiling_violation_pct_max (5%), add warning.
    2) Trivial necessity: If mean(X) > 0.90 OR std(X) < 0.05, add warning.
    3) Negation check: If both X and ~X have Cons_Nec >= contradictory_cons_min, add contradictory warning.
    """
    warnings: List[str] = []
    if outcome_col not in cases_df.columns:
        return pd.DataFrame(columns=["Condition", "ConsNec", "CovNec", "Necessary?"]), warnings
    y = cases_df[outcome_col].astype(float)
    y_arr = y.values
    n = len(y_arr)
    sum_y = y.sum()
    if sum_y <= 0 or n == 0:
        return pd.DataFrame(columns=["Condition", "ConsNec", "CovNec", "Necessary?"]), warnings

    rows: List[Dict[str, Any]] = []
    cons_by_base: Dict[str, float] = {}  # base condition name -> max of Cons for C and ~C (for contradictory check)

    for c in conditions:
        if c not in cases_df.columns:
            continue
        x = cases_df[c].astype(float)
        x_arr = x.values
        nx_arr = 1.0 - x_arr
        sum_x = float(x.sum())
        # Ceiling: Y > X by more than ceiling_tolerance
        violations = sum(1 for i in range(n) if y_arr[i] - x_arr[i] > ceiling_tolerance)
        violation_rate_pct = 100.0 * violations / n if n else 0
        if violation_rate_pct > ceiling_violation_pct_max:
            warnings.append(f"Condition {c}: potential ceiling violations detected — necessity may not hold (violation rate {violation_rate_pct:.1f}%).")
        # Trivial
        mean_x = float(x.mean())
        std_x = float(x.std()) if n > 1 else 0.0
        if mean_x > 0.90 or (std_x < 0.05 and std_x == std_x):
            warnings.append(f"Condition {c}: shows little variance; necessity may be trivial (mean={mean_x:.2f}, std={std_x:.2f}).")
        # C necessary for Y
        s_xy = sum(min(a, b) for a, b in zip(x_arr, y_arr))
        cons_c = s_xy / sum_y if sum_y else 0.0
        cov_c = s_xy / sum_x if sum_x > 0 else 0.0
        necessary_c = cons_c >= threshold_cons and cov_c >= threshold_cov
        rows.append({
            "Condition": c,
            "ConsNec": round(cons_c, 4),
            "CovNec": round(cov_c, 4),
            "Necessary?": "TRUE" if necessary_c else "FALSE",
        })
        cons_by_base[c] = max(cons_by_base.get(c, 0), cons_c)
        # ~C
        sum_nx = float((1 - x).sum())
        s_ny = sum(min(a, b) for a, b in zip(nx_arr, y_arr))
        cons_n = s_ny / sum_y if sum_y else 0.0
        cov_n = s_ny / sum_nx if sum_nx > 0 else 0.0
        necessary_n = cons_n >= threshold_cons and cov_n >= threshold_cov
        rows.append({
            "Condition": f"~{c}",
            "ConsNec": round(cons_n, 4),
            "CovNec": round(cov_n, 4),
            "Necessary?": "TRUE" if necessary_n else "FALSE",
        })
        cons_by_base[c] = max(cons_by_base.get(c, 0), cons_n)
        # Contradictory: both C and ~C approach necessity
        if cons_c >= contradictory_cons_min and cons_n >= contradictory_cons_min:
            warnings.append(f"Condition {c} / ~{c}: contradictory necessity detected — inspect calibration.")

    df = pd.DataFrame(rows)
    if df.empty:
        return df, warnings
    df = df.sort_values("ConsNec", ascending=False).reset_index(drop=True)
    return df, warnings
