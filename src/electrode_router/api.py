"""Public API for audited routing and three-layer material-mask export."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import time

from .ring_router import RingSettings
from .rules import ProcessRules
from .serialization import write_json
from .simulation_export import export_simulation_gds
from .symmetry import SymmetrySettings
from .workflow import run_ring_workflow


@dataclass(frozen=True)
class LayoutResult:
    """Paths and audited results from one newly created output directory."""

    output_dir: Path
    summary: dict
    files: tuple[str, ...]

    @property
    def electrode_count(self):
        return self.summary["capacity_interval"]["lower_bound"]

    @property
    def routing_gds(self):
        return self.output_dir / "routing.gds"

    @property
    def simulation_gds(self):
        report = self.summary.get("simulation_export", {})
        if not report.get("passed"):
            return None
        return self.output_dir / report["filename"]


def _layer_spec(value):
    if (not isinstance(value, (tuple, list)) or len(value) != 2
            or any(type(v) is not int or not 0 <= v <= 65535 for v in value)):
        raise ValueError("support_layer must be a (layer, datatype) pair of integers in [0, 65535]")
    return tuple(value)


def run_layout(input_gds, output_dir, *, rules=None, search=None, symmetry=None,
               support_layer=(10, 0), previews=False, save_navigation=False,
               simulation=True, progress=None):
    """Place electrodes and route independent wires to an existing support rim.

    All physical lengths and coordinates are in micrometres. ``output_dir``
    must not already exist; input GDS files are read-only. A successful return
    means that the exported routing GDS passed independent integer-grid
    checks. It does not mean that the continuous optimum has been proved.

    ``progress(stage, fraction)`` is an optional callback. Fractions describe
    work stages, not elapsed-time fractions or an ETA. The MILP time limit in
    ``search`` excludes geometry construction and export/audit time.

    A nonempty audited layout is converted to a three-layer simulation GDS by
    default. A zero-electrode layout is reported explicitly and has no Au mask.
    Geometry failures raise an exception and leave diagnostics in the new run
    directory. Existing files are never overwritten by starting another run.
    """
    source = Path(input_gds).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Input GDS does not exist: {source}")
    if source.suffix.lower() != ".gds":
        raise ValueError("Input must be a .gds file")
    rules = rules if rules is not None else ProcessRules()
    search = search if search is not None else RingSettings()
    symmetry = symmetry if symmetry is not None else SymmetrySettings()
    rules.validate()
    search.validate()
    symmetry.validate()
    support_layer = _layer_spec(support_layer)
    if any(type(v) is not bool for v in (previews, save_navigation, simulation)):
        raise ValueError("previews, save_navigation and simulation must be booleans")
    if progress is not None and not callable(progress):
        raise TypeError("progress must be callable or None")
    if previews:
        try:
            import matplotlib  # noqa: F401
        except ImportError as exc:
            raise ImportError('Preview images require pip install "electrode-router[preview]"') from exc
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    try:
        summary, files = run_ring_workflow(
            source, output, rules, support_spec=support_layer, search=search,
            symmetry=symmetry, progress=progress, previews=previews,
            save_navigation=save_navigation,
        )
        summary["status"] = "routing_audit_passed"
        if simulation and summary["capacity_interval"]["lower_bound"]:
            def simulation_progress(stage):
                if progress is not None:
                    progress(stage, 0.99)

            destination = output / f"{source.stem}_pre_simulation.gds"
            layers = summary["routing"]["gds_roundtrip_audit"]["output_layers"]
            report = export_simulation_gds(output / "routing.gds", destination, layers,
                                           progress=simulation_progress)
            report["filename"] = destination.name
            write_json(output / "simulation_export.json", report)
            summary["simulation_export"] = report
            files.extend([destination.name, "simulation_export.json"])
        else:
            summary["simulation_export"] = {
                "passed": False,
                "status": "skipped_empty_layout" if simulation else "disabled",
            }
        summary["status"] = "complete"
        summary["actual_total_seconds"] = time.perf_counter() - started
        summary["files"] = files
        write_json(output / "summary.json", summary)
    except Exception as exc:
        write_json(output / "failure.json", {
            "status": "failed", "exception": type(exc).__name__, "message": str(exc),
            "actual_seconds": time.perf_counter() - started,
            "input_path": str(source),
            "scope": "Incomplete runs are not successful layout results; inspect individual audit reports.",
        })
        raise
    if progress is not None:
        progress("Completed routing and requested export audits", 1.0)
    return LayoutResult(output, summary, tuple(files))


def export_simulation_from_run(run_dir, destination=None, *, progress=None):
    """Postprocess one saved, audited core run without solving it again.

    This reads ``summary.json`` and ``integer_polygon_audit.json`` and binds
    them to the routing bytes through SHA-256. No web status database or
    original input file is needed. Moved result directories remain usable.
    ``destination`` must be new; a separate audit report is returned.
    """
    run = Path(run_dir).expanduser().resolve()
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    audit = json.loads((run / "integer_polygon_audit.json").read_text(encoding="utf-8"))
    routing = run / "routing.gds"
    if not audit.get("passed") or not summary.get("capacity_interval", {}).get("integer_polygon_lower_verified"):
        raise ValueError("The saved run does not have a successful routing audit")
    if sha256(routing.read_bytes()).hexdigest() != audit.get("output_sha256"):
        raise ValueError("routing.gds no longer matches its saved integer-grid audit")
    if audit.get("network_count", 0) < 1:
        raise ValueError("A zero-electrode layout has no Au or electrode-opening mask")
    layers = summary["routing"]["gds_roundtrip_audit"]["output_layers"]
    if destination is None:
        # Normalize either path separator so saved Windows runs are portable.
        name = summary["input_path"].replace("\\", "/").rsplit("/", 1)[-1]
        destination = run / f"{Path(name).stem}_pre_simulation.gds"
    return export_simulation_gds(routing, destination, layers, progress=progress)
