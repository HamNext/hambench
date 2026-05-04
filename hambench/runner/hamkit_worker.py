from __future__ import annotations

"""Isolated HamKit worker used to keep each pyATB invocation case-local."""

import argparse
import json
import os
import traceback
from pathlib import Path

from .adapters import _run_hamkit_postprocess_local


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one Hambench HamKit postprocess call")
    parser.add_argument("--request", required=True, help="Path to the JSON request payload")
    parser.add_argument("--result", required=True, help="Path to the JSON result payload")
    args = parser.parse_args(argv)

    request_path = Path(args.request).expanduser().resolve()
    result_path = Path(args.result).expanduser().resolve()
    payload = json.loads(request_path.read_text(encoding="utf-8"))
    output_dir = Path(str(payload["output_dir"])).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(output_dir)

    try:
        result = _run_hamkit_postprocess_local(
            prediction_hamiltonian_path=Path(str(payload["prediction_hamiltonian_path"])).expanduser().resolve(),
            graph_data_path=Path(str(payload["graph_data_path"])).expanduser().resolve(),
            structure_path=(
                Path(str(payload["structure_path"])).expanduser().resolve()
                if payload.get("structure_path") not in (None, "")
                else None
            ),
            output_dir=output_dir,
            ham_type=str(payload.get("ham_type") or "openmx"),
            tasks=[str(item) for item in (payload.get("tasks") or [])],
            model_id=str(payload.get("model_id") or "service-postprocess"),
            task_options=dict(payload.get("task_options") or {}),
        )
        response = {
            "status": "success",
            "result": {
                "outputs": {str(key): str(value) for key, value in result.outputs.items()},
                "report_path": str(result.report_path.expanduser().resolve()),
                "backend_used": str(result.backend_used),
                "fermi_energy": result.fermi_energy,
                "valence_band_maximum": result.valence_band_maximum,
                "electron_num": result.electron_num,
                "fermi_energy_path": (
                    str(result.fermi_energy_path.expanduser().resolve())
                    if result.fermi_energy_path is not None
                    else None
                ),
                "diagnostics": result.diagnostics,
                "errors": list(result.errors),
            },
        }
        result_path.write_text(json.dumps(response, indent=2, sort_keys=True), encoding="utf-8")
        return 0
    except Exception as exc:
        response = {
            "status": "failed",
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        result_path.write_text(json.dumps(response, indent=2, sort_keys=True), encoding="utf-8")
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
