"""
Configurational topography: proximity of cases to parsimonious solution configurations.

Pure, vectorized functions for:
- Parsing solution terms into config target vectors (present/absent/eliminated).
- Proximity methods: weighted Euclidean, fuzzy (min/product), cosine.
- PCA projection for 2D plotting.

All functions are deterministic and handle edge cases (zero active terms, NaNs, missing predictors).
"""

from __future__ import annotations

import numpy as np
from typing import List, Optional, Tuple, Dict, Any
import re

# Optional sklearn for PCA; fail gracefully if not installed
try:
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

try:
    from scipy.spatial import ConvexHull
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


def parse_config_terms(
    terms: List[str],
    conditions: List[str],
) -> List[Dict[str, Optional[int]]]:
    """
    Parse solution terms (e.g. ['A*~B', 'C']) into per-config target states.

    Each config is a dict: condition -> 1 (present), 0 (absent), or None (eliminated).
    Terms are split by '*' and '~' indicates absence.

    Parameters
    ----------
    terms : list of str
        Solution term strings, e.g. ["A*~B*C", "D*~E"].
    conditions : list of str
        Full list of condition names (order preserved).

    Returns
    -------
    list of dict
        One dict per config; keys = conditions, values = 1, 0, or None.
    """
    if not conditions:
        return []
    out: List[Dict[str, Optional[int]]] = []
    for term in (terms or []):
        term = (term or "").strip()
        tokens = [t.strip() for t in re.split(r"\s*\*\s*", term) if t.strip()]
        config: Dict[str, Optional[int]] = {}
        for c in conditions:
            neg = "~" + c
            if neg in tokens:
                config[c] = 0
            elif c in tokens:
                config[c] = 1
            else:
                config[c] = None
        out.append(config)
    return out


def config_targets_and_weights(
    configs: List[Dict[str, Optional[int]]],
    conditions: List[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build target matrix T (1/0 for active, 0.5 for embedding of None) and weight matrix W (1 active, 0 none).

    T and W have shape (n_configs, n_conditions). For distance computations use T with W as mask;
    for PCA embedding use T with 0.5 where W==0.

    Returns
    -------
    T : np.ndarray
        (n_configs, n_conditions). Values 1.0, 0.0, or 0.5 (for embedding of eliminated).
    W : np.ndarray
        (n_configs, n_conditions). 1.0 where condition is active, 0.0 where eliminated.
    """
    n_c = len(configs)
    n_l = len(conditions)
    T = np.full((n_c, n_l), 0.5, dtype=np.float64)
    W = np.zeros((n_c, n_l), dtype=np.float64)
    for j, cfg in enumerate(configs):
        for l, cond in enumerate(conditions):
            v = cfg.get(cond)
            if v is None:
                T[j, l] = 0.5
                W[j, l] = 0.0
            else:
                T[j, l] = float(v)
                W[j, l] = 1.0
    return T, W


def safe_matrix(
    M: np.ndarray,
    fill_nan: float = 0.5,
) -> np.ndarray:
    """Replace NaN with fill_nan; return float64 array. Does not modify original if no NaN."""
    M = np.asarray(M, dtype=np.float64)
    if np.any(np.isnan(M)):
        M = np.where(np.isnan(M), fill_nan, M)
    return M


def weighted_euclidean_closeness(
    M: np.ndarray,
    T: np.ndarray,
    W: np.ndarray,
) -> np.ndarray:
    """
    D(i,j) = sqrt( sum_l W_jl * (M_il - T_jl)^2 / max(sum_l W_jl, 1) ).
    Closeness(i,j) = 1 / (1 + D(i,j)).

    M : (n_cases, n_conditions), T, W : (n_configs, n_conditions).
    Returns (n_cases, n_configs).
    """
    M = safe_matrix(M)
    n_cases, n_cond = M.shape
    n_configs = T.shape[0]
    # (n_cases, n_cond) vs (n_configs, n_cond) -> broadcast
    # D2[i,j] = sum_l W_jl * (M_il - T_jl)^2
    diff = M[:, np.newaxis, :] - T[np.newaxis, :, :]  # (n_cases, n_configs, n_cond)
    sum_w = np.maximum(W.sum(axis=1), 1.0)  # (n_configs,)
    D2 = (W[np.newaxis, :, :] * (diff ** 2)).sum(axis=2)  # (n_cases, n_configs)
    D2 = D2 / sum_w[np.newaxis, :]
    D = np.sqrt(np.maximum(D2, 0.0))
    return 1.0 / (1.0 + D)


def fuzzy_membership_min(
    M: np.ndarray,
    T: np.ndarray,
    W: np.ndarray,
) -> np.ndarray:
    """
    Set-theoretic: for each active term l, use m_il if present else (1-m_il).
    Membership(i,j) = min over active l of that value. Closeness = Membership.

    Returns (n_cases, n_configs).
    """
    M = safe_matrix(M)
    # contrib[i,j,l] = m_il if T_jl==1 else (1-m_il) for active; we take min over l where W_jl==1
    # For inactive l we must not affect min: use 1.0 so min ignores them.
    contrib = np.where(T[np.newaxis, :, :] >= 0.5, M[:, np.newaxis, :], 1.0 - M[:, np.newaxis, :])
    contrib = np.where(W[np.newaxis, :, :] > 0.5, contrib, 1.0)
    # min over axis 2; if all inactive (row of W all 0), we get 1.0 -> set to 0
    membership = np.min(contrib, axis=2)
    n_active = W.sum(axis=1)  # (n_configs,)
    membership = np.where(n_active[np.newaxis, :] >= 1.0, membership, 0.0)
    return membership


def fuzzy_membership_product(
    M: np.ndarray,
    T: np.ndarray,
    W: np.ndarray,
) -> np.ndarray:
    """
    Product t-norm: prod over active l of (m_il if present else (1-m_il)).
    Returns (n_cases, n_configs).
    """
    M = safe_matrix(M)
    contrib = np.where(T[np.newaxis, :, :] >= 0.5, M[:, np.newaxis, :], 1.0 - M[:, np.newaxis, :])
    contrib = np.where(W[np.newaxis, :, :] > 0.5, contrib, 1.0)
    # product over axis 2; use 1.0 for inactive so product unchanged
    membership = np.prod(contrib, axis=2)
    n_active = W.sum(axis=1)
    membership = np.where(n_active[np.newaxis, :] >= 1.0, membership, 0.0)
    return membership


def cosine_closeness(
    M: np.ndarray,
    T: np.ndarray,
    W: np.ndarray,
) -> np.ndarray:
    """
    Cosine similarity between case vector and config target over active terms only.
    Closeness = (cosine + 1) / 2 to map [-1,1] -> [0,1]. Zero norm -> 0.5.

    Returns (n_cases, n_configs).
    """
    M = safe_matrix(M)
    n_cases, n_cond = M.shape
    n_configs = T.shape[0]
    # Masked: x_i = M_i * W_j, y_j = T_j * W_j (elementwise)
    # cosine(i,j) = dot(x_i, y_j) / (norm(x_i)*norm(y_j) + eps)
    M_masked = M[:, np.newaxis, :] * W[np.newaxis, :, :]
    T_masked = T * W
    dot = (M_masked * T_masked[np.newaxis, :, :]).sum(axis=2)
    norm_m = np.sqrt((M_masked ** 2).sum(axis=2)) + 1e-12
    norm_t = np.sqrt((T_masked ** 2).sum(axis=1)) + 1e-12
    cosine = dot / (norm_m * norm_t[np.newaxis, :])
    cosine = np.clip(cosine, -1.0, 1.0)
    # Handle configs with zero active terms
    n_active = W.sum(axis=1)
    cosine = np.where(n_active[np.newaxis, :] >= 1.0, cosine, 0.0)
    return (cosine + 1.0) / 2.0


def config_embedding_vectors(
    configs: List[Dict[str, Optional[int]]],
    conditions: List[str],
) -> np.ndarray:
    """
    Centers for PCA: t_jl for active terms, 0.5 for None. Shape (n_configs, n_conditions).
    (Kept for reference; plotting now uses empirical_config_centers.)
    """
    T, _ = config_targets_and_weights(configs, conditions)
    return T


def empirical_config_centers(
    X: np.ndarray,
    S: np.ndarray,
    tau: float = 0.5,
    min_cases: int = 3,
    top_n_fallback: int = 5,
    eps: float = 1e-9,
) -> np.ndarray:
    """
    Compute empirical center for each configuration: weighted centroid of cases that
    match the configuration (in predictor space). Uses only strong-member cases so
    weak matches do not pull the center to the middle.

    X : (n_cases, k_predictors) calibrated predictor space, values in [0,1].
    S : (n_cases, n_configs) case→config scores (closeness/membership), values in [0,1].

    Returns C : (n_configs, k_predictors).
    """
    X = np.asarray(X, dtype=np.float64)
    S = np.asarray(S, dtype=np.float64)
    n_cases, k = X.shape
    n_configs = S.shape[1]
    C = np.zeros((n_configs, k), dtype=np.float64)
    for j in range(n_configs):
        scores = S[:, j]
        mask = scores >= tau
        n_strong = np.sum(mask)
        if n_strong < min_cases:
            # Fallback: top N cases by score
            top_idx = np.argsort(scores)[::-1][:top_n_fallback]
            idx = top_idx
            weights = scores[idx]
        else:
            idx = np.where(mask)[0]
            weights = scores[idx]
        w_sum = weights.sum() + eps
        C[j, :] = (weights[:, np.newaxis] * X[idx, :]).sum(axis=0) / w_sum
    return C


def run_pca_on_predictor_space(
    X_cases: np.ndarray,
    X_centers: np.ndarray,
    n_components: int = 2,
    standardize: bool = True,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fit PCA on stacked [X_cases; X_centers] so both cases and configuration centers
    are embedded in the same 2D space. Prevents centers from being squashed.

    Returns cases_2d (n_cases, 2), centers_2d (n_centers, 2).
    """
    X_cases = safe_matrix(X_cases)
    X_centers = np.asarray(X_centers, dtype=np.float64)
    if not HAS_SKLEARN or X_cases.shape[1] == 0:
        # Fallback: first two dimensions
        n_comp = min(2, X_cases.shape[1])
        if n_comp < 2:
            pad = np.zeros((X_cases.shape[0], 2 - n_comp))
            cases_2d = np.hstack([X_cases[:, :n_comp], pad])
            pad_c = np.zeros((X_centers.shape[0], 2 - n_comp))
            centers_2d = np.hstack([X_centers[:, :n_comp], pad_c])
        else:
            cases_2d = X_cases[:, :2].copy()
            centers_2d = X_centers[:, :2].copy()
        return cases_2d, centers_2d
    stack = np.vstack([X_cases, X_centers])
    if standardize:
        scaler = StandardScaler()
        stack_sc = scaler.fit_transform(stack)
    else:
        stack_sc = stack
    n_comp = min(n_components, stack_sc.shape[1], stack_sc.shape[0] - 1)
    if n_comp < 1:
        return np.zeros((X_cases.shape[0], 2)), np.zeros((X_centers.shape[0], 2))
    pca = PCA(n_components=n_comp, random_state=random_state)
    transformed = pca.fit_transform(stack_sc)
    n_cases = X_cases.shape[0]
    if n_comp == 1:
        cases_2d = np.column_stack([transformed[:n_cases, 0], np.zeros(n_cases)])
        centers_2d = np.column_stack([transformed[n_cases:, 0], np.zeros(X_centers.shape[0])])
    else:
        cases_2d = transformed[:n_cases, :2].copy()
        centers_2d = transformed[n_cases:, :2].copy()
    return cases_2d, centers_2d


def run_pca_on_predictor_space_k(
    X_cases: np.ndarray,
    X_centers: np.ndarray,
    n_components: int = 2,
    standardize: bool = True,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, Any, np.ndarray]:
    """
    Fit PCA on stacked [X_cases; X_centers]; return k-D positions and variance explained.

    Returns
    -------
    cases_kd : (n_cases, k)
    centers_kd : (n_centers, k)
    pca : fitted PCA or None
    explained_variance_ratio : (k,) or empty
    """
    X_cases = safe_matrix(X_cases)
    X_centers = np.asarray(X_centers, dtype=np.float64)
    k = min(n_components, 3)
    if not HAS_SKLEARN or X_cases.shape[1] == 0:
        n_comp = min(k, X_cases.shape[1])
        if n_comp < k:
            pad = np.zeros((X_cases.shape[0], k - n_comp))
            cases_kd = np.hstack([X_cases[:, :n_comp], pad])
            pad_c = np.zeros((X_centers.shape[0], k - n_comp))
            centers_kd = np.hstack([X_centers[:, :n_comp], pad_c])
        else:
            cases_kd = X_cases[:, :k].copy()
            centers_kd = X_centers[:, :k].copy()
        return cases_kd, centers_kd, None, np.array([])
    stack = np.vstack([X_cases, X_centers])
    if standardize:
        scaler = StandardScaler()
        stack_sc = scaler.fit_transform(stack)
    else:
        stack_sc = stack
    n_comp = min(k, stack_sc.shape[1], stack_sc.shape[0] - 1)
    if n_comp < 1:
        n_c, n_cent = X_cases.shape[0], X_centers.shape[0]
        return np.zeros((n_c, k)), np.zeros((n_cent, k)), None, np.array([])
    pca = PCA(n_components=n_comp, random_state=random_state)
    transformed = pca.fit_transform(stack_sc)
    n_cases = X_cases.shape[0]
    # Pad to k dimensions if n_comp < k
    if n_comp == 1:
        cases_kd = np.column_stack([transformed[:n_cases, 0], np.zeros(n_cases)] + ([] if k == 2 else [np.zeros(n_cases)]))
        centers_kd = np.column_stack([transformed[n_cases:, 0], np.zeros(X_centers.shape[0])] + ([] if k == 2 else [np.zeros(X_centers.shape[0])]))
    else:
        cases_kd = transformed[:n_cases, :n_comp].copy()
        centers_kd = transformed[n_cases:, :n_comp].copy()
    if n_comp < k:
        pad_c = np.zeros((cases_kd.shape[0], k - n_comp))
        cases_kd = np.hstack([cases_kd, pad_c])
        pad_cent = np.zeros((centers_kd.shape[0], k - n_comp))
        centers_kd = np.hstack([centers_kd, pad_cent])
    evr = getattr(pca, "explained_variance_ratio_", np.array([]))
    return cases_kd, centers_kd, pca, evr


def empirical_centers_in_embedding_space(
    cases_embedding: np.ndarray,
    nearest_idx: np.ndarray,
    n_configs: int,
) -> np.ndarray:
    """
    Config centers in the displayed embedding space (2D or 3D): empirical mean of
    embedded case coordinates assigned to each config. Shape (n_configs, k).
    """
    k = cases_embedding.shape[1]
    centers = np.zeros((n_configs, k), dtype=np.float64)
    for j in range(n_configs):
        mask = nearest_idx == j
        if np.any(mask):
            centers[j, :] = np.mean(cases_embedding[mask, :], axis=0)
        else:
            centers[j, :] = np.nan
    return centers


def assignment_margin(
    closeness: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    For each case: nearest and second-nearest config, distances (1 - closeness), margin.

    Returns
    -------
    nearest_idx : (n_cases,)
    second_idx : (n_cases,)
    dist_nearest : (n_cases,) 1 - closeness to nearest
    dist_second : (n_cases,) 1 - closeness to second nearest
    margin : (n_cases,) dist_second - dist_nearest (positive = clear assignment)
    """
    if closeness.size == 0:
        n = 0
        return (
            np.array([], dtype=np.int64),
            np.array([], dtype=np.int64),
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
        )
    n_cases = closeness.shape[0]
    # distance = 1 - closeness (so smaller = closer)
    dist = 1.0 - np.asarray(closeness, dtype=np.float64)
    sorted_idx = np.argsort(dist, axis=1)
    nearest_idx = sorted_idx[:, 0]
    # Second-nearest: column index 1 if n_configs > 1 else same as nearest
    if closeness.shape[1] == 1:
        second_idx = nearest_idx.copy()
    else:
        second_idx = sorted_idx[:, 1]
    dist_nearest = dist[np.arange(n_cases), nearest_idx]
    dist_second = dist[np.arange(n_cases), second_idx]
    margin = dist_second - dist_nearest
    return nearest_idx, second_idx, dist_nearest, dist_second, margin


def voronoi_grid_2d(
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    centers_2d: np.ndarray,
    grid_n: int = 200,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Dense grid over [x_min,x_max] x [y_min,y_max]; each cell labeled with nearest config index.
    Returns x_edges (grid_n+1), y_edges (grid_n+1), Z (grid_n, grid_n) config index.
    """
    x_edges = np.linspace(x_min, x_max, grid_n + 1)
    y_edges = np.linspace(y_min, y_max, grid_n + 1)
    xx = (x_edges[:-1] + x_edges[1:]) / 2
    yy = (y_edges[:-1] + y_edges[1:]) / 2
    grid_x, grid_y = np.meshgrid(xx, yy)
    # (grid_n, grid_n, 1) vs (n_configs, 2) -> distances (grid_n, grid_n, n_configs)
    pts = np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)
    d2 = ((pts[:, np.newaxis, :] - centers_2d[np.newaxis, :, :]) ** 2).sum(axis=2)
    labels = np.argmin(d2, axis=1)
    Z = labels.reshape(grid_n, grid_n)
    return x_edges, y_edges, Z


def voronoi_boundary_segments(
    Z: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Line segments where Z changes between neighbors (for boundary-only Voronoi).
    Returns list of (x_seg, y_seg) each length 2.
    """
    ny, nx = Z.shape
    segments = []
    for i in range(ny):
        for j in range(nx - 1):
            if Z[i, j] != Z[i, j + 1]:
                x_b = x_edges[j + 1]
                y0, y1 = y_edges[i], y_edges[i + 1] if i + 1 < len(y_edges) else y_edges[i]
                segments.append((np.array([x_b, x_b]), np.array([y0, y1])))
    for i in range(ny - 1):
        for j in range(nx):
            if Z[i, j] != Z[i + 1, j]:
                y_b = y_edges[i + 1]
                x0, x1 = x_edges[j], x_edges[j + 1] if j + 1 < len(x_edges) else x_edges[j]
                segments.append((np.array([x0, x1]), np.array([y_b, y_b])))
    return segments


def convex_hull_per_config(
    x: np.ndarray,
    y: np.ndarray,
    nearest_idx: np.ndarray,
    n_configs: int,
) -> List[Optional[Tuple[np.ndarray, np.ndarray]]]:
    """
    Convex hull of assigned cases per config in 2D. Returns list of (x_hull, y_hull) or None if <3 points.
    """
    out: List[Optional[Tuple[np.ndarray, np.ndarray]]] = []
    if not HAS_SCIPY:
        return [None] * n_configs
    for j in range(n_configs):
        mask = nearest_idx == j
        pts = np.column_stack([x[mask], y[mask]])
        if pts.shape[0] < 3:
            out.append(None)
            continue
        try:
            hull = ConvexHull(pts)
            out.append((pts[hull.vertices, 0], pts[hull.vertices, 1]))
        except Exception:
            out.append(None)
    return out


def run_pca_and_project(
    X_cases: np.ndarray,
    X_centers: np.ndarray,
    n_components: int = 2,
    standardize: bool = True,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, Any, Any]:
    """
    Fit PCA on standardized X_cases (optionally), transform both cases and centers to 2D.

    Returns
    -------
    cases_2d : (n_cases, 2)
    centers_2d : (n_centers, 2)
    pca : fitted PCA or None if sklearn missing
    scaler : fitted StandardScaler or None
    """
    X_cases = safe_matrix(X_cases)
    X_centers = np.asarray(X_centers, dtype=np.float64)
    if not HAS_SKLEARN:
        # Fallback: first two dimensions only (no PCA)
        return X_cases[:, :2], X_centers[:, :2], None, None

    scaler = None
    if standardize:
        scaler = StandardScaler()
        X_cases_sc = scaler.fit_transform(X_cases)
        X_centers_sc = scaler.transform(X_centers)
    else:
        X_cases_sc = X_cases
        X_centers_sc = X_centers

    pca = PCA(n_components=min(n_components, X_cases_sc.shape[1], X_cases_sc.shape[0]), random_state=random_state)
    pca.fit(X_cases_sc)
    n_comp = min(2, pca.n_components_)
    cases_2d = pca.transform(X_cases_sc)[:, :n_comp]
    centers_2d = pca.transform(X_centers_sc)[:, :n_comp]
    if n_comp < 2:
        # Pad to 2D
        cases_2d = np.column_stack([cases_2d, np.zeros(len(cases_2d))])
        centers_2d = np.column_stack([centers_2d, np.zeros(len(centers_2d))])
    return cases_2d, centers_2d, pca, scaler


def proximity_matrix(
    M: np.ndarray,
    configs: List[Dict[str, Optional[int]]],
    conditions: List[str],
    method: str,
) -> np.ndarray:
    """
    Compute (n_cases, n_configs) closeness matrix for the given method.

    method : one of "weighted_euclidean", "fuzzy_min", "fuzzy_product", "cosine"
    """
    if not configs or not conditions:
        return np.zeros((M.shape[0], 0))
    T, W = config_targets_and_weights(configs, conditions)
    M = np.asarray(M, dtype=np.float64)
    if method == "weighted_euclidean":
        return weighted_euclidean_closeness(M, T, W)
    if method == "fuzzy_min":
        return fuzzy_membership_min(M, T, W)
    if method == "fuzzy_product":
        return fuzzy_membership_product(M, T, W)
    if method == "cosine":
        return cosine_closeness(M, T, W)
    raise ValueError(f"Unknown proximity method: {method}")


def distance_from_nearest(
    closeness: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    For each case, nearest config index and a "distance" for coloring (1 - closeness to nearest).
    So higher value = farther from all configs.

    Returns
    -------
    nearest_idx : (n_cases,) int array
    distance_1_minus_closeness : (n_cases,) float in [0,1]
    """
    if closeness.size == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float64)
    nearest_idx = np.argmax(closeness, axis=1)
    max_closeness = np.max(closeness, axis=1)
    dist = 1.0 - max_closeness
    return nearest_idx, dist


def run_pca_on_proximity_space(
    closeness: np.ndarray,
    n_configs: int,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Embed cases and configs in 2D using the proximity (closeness) matrix so that
    the visualization depends on the chosen method.

    Rows = cases (their closeness to each config) + configs (unit vectors: config j
    is close to itself). PCA on this (n_cases + n_configs) x n_configs matrix gives
    method-dependent 2D positions.

    Parameters
    ----------
    closeness : (n_cases, n_configs) float array
    n_configs : int

    Returns
    -------
    cases_2d : (n_cases, 2)
    centers_2d : (n_configs, 2)
    """
    n_cases = closeness.shape[0]
    # Stack: [cases rows; config unit vectors] so config j is at (0,...,1,...,0)
    config_rows = np.eye(n_configs, dtype=np.float64)
    P = np.vstack([closeness, config_rows])  # (n_cases + n_configs, n_configs)
    if not HAS_SKLEARN or n_configs == 0:
        # Fallback: use first two columns or pad
        if n_configs >= 2:
            return P[:n_cases, :2].copy(), P[n_cases:, :2].copy()
        pad = np.zeros((P.shape[0], 2 - P.shape[1])) if P.shape[1] < 2 else np.empty((P.shape[0], 0))
        P2 = np.hstack([P, pad])[:, :2]
        return P2[:n_cases], P2[n_cases:]
    n_comp = min(2, n_configs, P.shape[0] - 1)
    if n_comp < 1:
        return np.zeros((n_cases, 2)), np.zeros((n_configs, 2))
    pca = PCA(n_components=n_comp, random_state=random_state)
    transformed = pca.fit_transform(P)
    if n_comp == 1:
        cases_2d = np.column_stack([transformed[:n_cases, 0], np.zeros(n_cases)])
        centers_2d = np.column_stack([transformed[n_cases:, 0], np.zeros(n_configs)])
    else:
        cases_2d = transformed[:n_cases, :2].copy()
        centers_2d = transformed[n_cases:, :2].copy()
    return cases_2d, centers_2d


def _top3_distances(closeness: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    For each case, indices and distances (1 - closeness) of top-3 nearest configs.
    Returns top3_idx (n_cases, 3), top3_dist (n_cases, 3); padded with -1 and 1.0 if n_configs < 3.
    """
    n_cases, n_configs = closeness.shape
    dist = 1.0 - np.asarray(closeness, dtype=np.float64)
    k = min(3, n_configs)
    top_idx = np.argsort(dist, axis=1)[:, :k]
    top_dist = np.sort(dist, axis=1)[:, :k]
    if n_configs < 3:
        pad_idx = np.full((n_cases, 3), -1, dtype=np.int64)
        pad_dist = np.ones((n_cases, 3), dtype=np.float64)
        pad_idx[:, :k] = top_idx
        pad_dist[:, :k] = top_dist
        return pad_idx, pad_dist
    return top_idx, top_dist


def compute_topography(
    cases_df: np.ndarray,
    conditions: List[str],
    configs: List[Dict[str, Optional[int]]],
    method: str,
    n_components: int = 2,
    center_mode: str = "empirical",
) -> Dict[str, Any]:
    """
    Full topography pipeline: proximity matrix, PCA 2D/3D positions for cases and centers,
    nearest config, distance, margin, and optional 3D/variance.

    cases_df : (n_cases, n_conditions) array of membership scores.
    conditions : list of condition names (same order as columns in cases_df).
    configs : from parse_config_terms(terms, conditions).
    method : proximity method name.
    n_components : 2 or 3 for PCA dimensions.
    center_mode : "ideal" = 1/0 per condition (present=1, absent=0); "empirical" = weighted average of matching cases.

    Returns dict with:
      closeness (n_cases, n_configs),
      cases_2d (n_cases, 2), centers_2d (n_configs, 2),
      cases_3d (n_cases, 3), centers_3d (n_configs, 3) when n_components==3,
      explained_variance_ratio (k,) when PCA used,
      nearest_idx, second_idx, distance, dist_nearest, dist_second, margin,
      top3_idx (n_cases, 3), top3_dist (n_cases, 3),
      config_embedding (n_configs, n_conditions)
    """
    M = safe_matrix(cases_df)
    n_cases, n_cond = M.shape
    if M.shape[1] != len(conditions):
        raise ValueError("cases_df columns must match length of conditions")

    closeness = proximity_matrix(M, configs, conditions, method)
    n_configs = closeness.shape[1]
    # Ideal center = 1/0 per condition (present=1, absent=0). Empirical = weighted average of matching cases.
    if center_mode == "empirical":
        C = empirical_config_centers(M, closeness, tau=0.5)
    else:
        C = config_embedding_vectors(configs, conditions)
    k = max(2, min(3, n_components))
    cases_kd, centers_kd, pca, explained_variance_ratio = run_pca_on_predictor_space_k(
        M, C, n_components=k, random_state=42
    )
    cases_2d = cases_kd[:, :2]
    centers_2d = centers_kd[:, :2]
    cases_3d = cases_kd[:, :3].copy() if k >= 3 else np.column_stack([cases_2d, np.zeros(n_cases)])
    centers_3d = centers_kd[:, :3].copy() if k >= 3 else np.column_stack([centers_2d, np.zeros(n_configs)])

    nearest_idx, distance = distance_from_nearest(closeness)
    (
        _,
        second_idx,
        dist_nearest,
        dist_second,
        margin,
    ) = assignment_margin(closeness)
    top3_idx, top3_dist = _top3_distances(closeness)

    out: Dict[str, Any] = {
        "closeness": closeness,
        "cases_2d": cases_2d,
        "centers_2d": centers_2d,
        "cases_3d": cases_3d,
        "centers_3d": centers_3d,
        "explained_variance_ratio": explained_variance_ratio,
        "nearest_idx": nearest_idx,
        "second_idx": second_idx,
        "distance": distance,
        "dist_nearest": dist_nearest,
        "dist_second": dist_second,
        "margin": margin,
        "top3_idx": top3_idx,
        "top3_dist": top3_dist,
        "config_embedding": config_embedding_vectors(configs, conditions),
    }
    return out
