"""
spec_builder.py - Build and validate spec.json files
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any


def build_spec(
    dataset: str,
    outcome: str,
    conditions: List[str],
    year: Optional[int] = None,
    negated: Optional[List[str]] = None,
    negate_outcome: bool = False,
    calibration_enabled: bool = False,
    calibration_thresholds: Optional[Dict[str, Dict[str, float]]] = None,
    incl_cut: float = 0.8,
    n_cut: int = 1,
    pri_cut: float = 0.5,
    include_remainders: bool = False,
    solution_type: str = "all",
    directional_expectations: Optional[Dict[str, List[str]]] = None,
    label: Optional[str] = None
) -> Dict[str, Any]:
    spec = {
        "meta": {"label": label or "", "created": datetime.now().isoformat()},
        "dataset": dataset,
        "outcome": outcome,
        "conditions": conditions,
        "truth_table": {"incl_cut": incl_cut, "n_cut": n_cut, "pri_cut": pri_cut, "include_remainders": include_remainders},
        "solution_type": solution_type,
        "calibration": {"enabled": calibration_enabled, "method": "direct" if calibration_enabled else None, "thresholds": calibration_thresholds or {}}
    }
    if year is not None:
        spec["year"] = year
    if negated:
        spec["negated"] = negated
    if negate_outcome:
        spec["negate_outcome"] = True
    if directional_expectations:
        spec["directional_expectations"] = directional_expectations
    return spec


def save_spec(spec: Dict[str, Any], output_path: str) -> None:
    with open(output_path, 'w') as f:
        json.dump(spec, f, indent=2)


def load_spec(spec_path: str) -> Dict[str, Any]:
    with open(spec_path, 'r') as f:
        return json.load(f)


def validate_spec_dict(spec: Dict[str, Any]) -> List[str]:
    errors = []
    for field in ["dataset", "outcome", "conditions"]:
        if field not in spec:
            errors.append(f"Missing required field: {field}")
    if "dataset" in spec and not Path(spec["dataset"]).exists():
        errors.append(f"Dataset file not found: {spec['dataset']}")
    if "conditions" in spec and (not isinstance(spec["conditions"], list) or len(spec["conditions"]) == 0):
        errors.append("conditions must be a non-empty list")
    if "truth_table" in spec:
        tt = spec["truth_table"]
        if "incl_cut" in tt:
            v = tt["incl_cut"]
            if not isinstance(v, (int, float)) or v < 0 or v > 1:
                errors.append("incl_cut must be between 0 and 1")
        if "n_cut" in tt:
            v = tt["n_cut"]
            if not isinstance(v, int) or v < 0:
                errors.append("n_cut must be >= 0")
        if "pri_cut" in tt:
            v = tt["pri_cut"]
            if not isinstance(v, (int, float)) or v < 0 or v > 1:
                errors.append("pri_cut must be between 0 and 1")
    return errors
