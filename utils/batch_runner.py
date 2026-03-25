"""
batch_runner.py - Run QCA analyses across parameter grids for robustness checks
"""

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional
import itertools

from spec_builder import build_spec, save_spec, load_spec

# Repository root (parent of utils/) — avoids depending on the shell's current directory.
_FSQCA_ROOT = Path(__file__).resolve().parent.parent


def create_run_directory(base_dir: str = "runs", project_root: Optional[Path] = None) -> str:
    root = project_root if project_root is not None else _FSQCA_ROOT
    timestamp = datetime.now().strftime("%Y_%m_%d_%H%M")
    run_dir = root / base_dir / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return str(run_dir)


def run_qca_engine(spec_path: str, rscript_path: str = "Rscript", cwd: Optional[str] = None) -> Dict[str, Any]:
    run_dir = Path(spec_path).parent
    work_dir = Path(cwd) if cwd else _FSQCA_ROOT
    cmd = [rscript_path, "engine/run_qca.R", str(spec_path)]
    try:
        result = subprocess.run(cmd, cwd=work_dir, capture_output=True, text=True, check=True)
        results_path = run_dir / "results.json"
        if results_path.exists():
            with open(results_path, 'r') as f:
                results = json.load(f)
            return {"success": True, "results": results, "stdout": result.stdout, "stderr": result.stderr}
        return {"success": False, "error": "results.json not found after run", "stdout": result.stdout, "stderr": result.stderr}
    except subprocess.CalledProcessError as e:
        return {"success": False, "error": f"R script failed: {e}", "stdout": e.stdout, "stderr": e.stderr}


def generate_parameter_grid(base_spec: Dict[str, Any], incl_cut_values: List[float], n_cut_values: List[int], pri_cut_values: Optional[List[float]] = None) -> List[Dict[str, Any]]:
    if pri_cut_values is None:
        pri_cut_values = [base_spec["truth_table"]["pri_cut"]]
    specs = []
    for incl_cut, n_cut, pri_cut in itertools.product(incl_cut_values, n_cut_values, pri_cut_values):
        spec = base_spec.copy()
        spec["truth_table"] = {**spec["truth_table"], "incl_cut": incl_cut, "n_cut": n_cut, "pri_cut": pri_cut}
        specs.append(spec)
    return specs


def run_batch_analysis(base_spec: Dict[str, Any], incl_cut_values: List[float], n_cut_values: List[int], pri_cut_values: Optional[List[float]] = None, output_dir: Optional[str] = None, cwd: Optional[str] = None) -> Dict[str, Any]:
    work_dir = Path(cwd) if cwd else _FSQCA_ROOT
    if output_dir is None:
        output_dir = create_run_directory()
    else:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
    specs = generate_parameter_grid(base_spec, incl_cut_values, n_cut_values, pri_cut_values)
    results = []
    for i, spec in enumerate(specs):
        run_subdir = Path(output_dir) / f"run_{i+1:03d}_incl{spec['truth_table']['incl_cut']}_n{spec['truth_table']['n_cut']}_pri{spec['truth_table']['pri_cut']}"
        run_subdir.mkdir(parents=True, exist_ok=True)
        save_spec(spec, str(run_subdir / "spec.json"))
        run_result = run_qca_engine(str(run_subdir / "spec.json"), cwd=str(work_dir))
        results.append({"run_id": i+1, "run_dir": str(run_subdir), "parameters": {"incl_cut": spec["truth_table"]["incl_cut"], "n_cut": spec["truth_table"]["n_cut"], "pri_cut": spec["truth_table"]["pri_cut"]}, "success": run_result["success"], "results": run_result.get("results", {}), "error": run_result.get("error")})
    summary = {"batch_id": Path(output_dir).name, "total_runs": len(specs), "successful_runs": sum(1 for r in results if r["success"]), "failed_runs": sum(1 for r in results if not r["success"]), "runs": results}
    with open(Path(output_dir) / "batch_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)
    import csv
    rows = []
    for run in summary["runs"]:
        p = run["parameters"]
        if run["success"] and "summary" in run.get("results", {}):
            rs = run["results"]["summary"]
            rows.append({"run_id": run["run_id"], "incl_cut": p["incl_cut"], "n_cut": p["n_cut"], "pri_cut": p["pri_cut"], "parsimonious_terms": rs.get("parsimonious_terms", ""), "overall_consistency": rs.get("overall_consistency", ""), "overall_coverage": rs.get("overall_coverage", ""), "status": "success"})
        else:
            rows.append({"run_id": run["run_id"], "incl_cut": p["incl_cut"], "n_cut": p["n_cut"], "pri_cut": p["pri_cut"], "parsimonious_terms": "", "overall_consistency": "", "overall_coverage": "", "status": "failed"})
    if rows:
        with open(Path(output_dir) / "batch_summary.csv", 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    return summary


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python batch_runner.py <base_spec.json>")
        sys.exit(1)
    base_spec = load_spec(sys.argv[1])
    summary = run_batch_analysis(base_spec, [0.75, 0.80, 0.85], [1, 2, 3], cwd=str(_FSQCA_ROOT))
    print(f"Batch complete: {summary['successful_runs']}/{summary['total_runs']} successful")
