"""Command line interface without web, queue or monitoring dependencies."""
import argparse
import json
from pathlib import Path
import sys
from uuid import uuid4
from datetime import datetime

from .api import export_simulation_from_run, run_layout
from .ring_router import RingSettings
from .rules import ProcessRules
from .serialization import plain
from .symmetry import MODES, SymmetrySettings


def parser():
    command = argparse.ArgumentParser(description=__doc__)
    sub = command.add_subparsers(dest="command", required=True)
    route = sub.add_parser("route", help="Place electrodes and connect them to the existing rim")
    route.add_argument("input", type=Path, help="Path to an external input GDS")
    route.add_argument("--output", type=Path, help="New output directory (must not exist)")
    route.add_argument("--support-layer", type=int, default=10)
    route.add_argument("--support-datatype", type=int, default=0)
    route.add_argument("--electrode-diameter", type=float, default=30.0, metavar="UM")
    route.add_argument("--center-spacing", type=float, default=70.0, metavar="UM")
    route.add_argument("--radius", type=float, default=1500.0, metavar="UM")
    route.add_argument("--wire-width", type=float, default=5.0, metavar="UM")
    route.add_argument("--gap", type=float, default=4.0, metavar="UM")
    route.add_argument("--margin", type=float, default=4.0, metavar="UM")
    route.add_argument("--optimization-seconds", type=float, default=30.0,
                       help="Finite MILP budget in seconds; 0 means unlimited (not total runtime)")
    route.add_argument("--candidate-step", type=float, metavar="UM")
    route.add_argument("--routes-per-candidate", type=int, default=1)
    route.add_argument("--lane-half-steps", type=int, default=1)
    route.add_argument("--prefer-center", action="store_true")
    route.add_argument("--device-center", type=float, nargs=2, metavar=("X_UM", "Y_UM"))
    route.add_argument("--target-mode", choices=("auto", "circle", "polygon", "layer"), default="auto")
    route.add_argument("--target-center", type=float, nargs=2, metavar=("X_UM", "Y_UM"))
    route.add_argument("--target-radius", type=float, metavar="UM")
    route.add_argument("--target-width", type=float, default=20.0, metavar="UM")
    route.add_argument("--target-polygon", type=Path, help="JSON file containing outline vertices [[x,y], ...] in um")
    route.add_argument("--target-layer", type=int, nargs=2, metavar=("LAYER", "DATATYPE"))
    route.add_argument("--symmetry", choices=MODES, help="Enable hard electrode-position symmetry")
    route.add_argument("--axis-angle", type=float, default=0.0, metavar="DEGREES")
    route.add_argument("--symmetry-tolerance", type=float, metavar="UM")
    route.add_argument("--previews", action="store_true", help="Write PNG previews (requires preview extra)")
    route.add_argument("--save-navigation", action="store_true", help="Save potentially large graph and region artifacts")
    route.add_argument("--no-simulation", action="store_true", help="Skip the automatic three-layer export")
    post = sub.add_parser("simulation", help="Export three material masks from one audited run")
    post.add_argument("run_dir", type=Path)
    post.add_argument("--output", type=Path, help="New GDS destination; defaults to original-name_pre_simulation.gds")
    return command


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "simulation":
            report = export_simulation_from_run(args.run_dir, args.output, progress=lambda s: print(s, file=sys.stderr))
            print(json.dumps(report, indent=2, default=plain))
            return 0
        output = args.output or Path("results") / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8])
        rules = ProcessRules(
            electrode_diameter_um=args.electrode_diameter,
            minimum_center_spacing_um=args.center_spacing,
            electrode_region_radius_um=args.radius,
            wire_width_um=args.wire_width, spacing_um=args.gap, margin_um=args.margin,
        )
        polygon = json.loads(args.target_polygon.read_text(encoding="utf-8")) if args.target_polygon else None
        search = RingSettings(
            optimization_time_limit_s=None if args.optimization_seconds == 0 else args.optimization_seconds,
            candidate_step_um=args.candidate_step, routes_per_candidate=args.routes_per_candidate,
            lane_half_steps=args.lane_half_steps, prefer_center=args.prefer_center,
            device_center_um=args.device_center, target_mode=args.target_mode,
            target_center_um=args.target_center, target_radius_um=args.target_radius,
            target_width_um=args.target_width, target_polygon_um=polygon, target_layer=args.target_layer,
        )
        symmetry = SymmetrySettings(enabled=args.symmetry is not None, mode=args.symmetry or "auto",
                                    axis_angle_deg=args.axis_angle, tolerance_um=args.symmetry_tolerance)
        result = run_layout(
            args.input, output, rules=rules, search=search, symmetry=symmetry,
            support_layer=(args.support_layer, args.support_datatype),
            previews=args.previews, save_navigation=args.save_navigation,
            simulation=not args.no_simulation,
            progress=lambda stage, fraction: print(stage, file=sys.stderr),
        )
        print(json.dumps({
            "output_dir": str(result.output_dir), "verified_electrodes": result.electrode_count,
            "routing_gds": str(result.routing_gds),
            "simulation_gds": str(result.simulation_gds) if result.simulation_gds else None,
            "actual_total_seconds": result.summary["actual_total_seconds"],
            "continuous_optimality_proved": False,
        }, indent=2))
        return 0
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
