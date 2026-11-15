"""Exercise the public core using synthetic geometry and temporary files only."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import itertools
import json
import os
import subprocess
import sys
import unittest

import gdstk
import numpy as np
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from electrode_router import (
    ProcessRules, RingSettings, SymmetrySettings, export_simulation_from_run,
    export_simulation_gds, run_layout,
)
from electrode_router.conflict_constraints import cover_conflict_edges
from electrode_router.ring_audit import audit_ring_gds
from electrode_router.ring_router import settings_for_ring
from electrode_router.symmetry import group_metrics, matrices


def fixture(path, *, unit=1e-6, reserved_layer=False, tagged_target=False):
    """Write a square rim and two crossbars without calling solver helpers."""
    library = gdstk.Library(unit=unit, precision=1e-9)
    cell = library.new_cell("SUPPORT")
    rectangles = [
        ((-300, -300), (300, -270)), ((-300, 270), (300, 300)),
        ((-300, -270), (-270, 270)), ((270, -270), (300, 270)),
        ((-300, -18), (300, 18)), ((-18, -300), (18, 300)),
    ]
    scale = 1e-6 / unit
    for a, b in rectangles:
        cell.add(gdstk.rectangle(np.asarray(a)*scale, np.asarray(b)*scale, layer=10))
    if tagged_target:
        for a, b in rectangles[:4]:
            cell.add(gdstk.rectangle(np.asarray(a)*scale, np.asarray(b)*scale, layer=50))
    if reserved_layer:
        cell.add(gdstk.rectangle((350*scale, 350*scale), (351*scale, 351*scale), layer=20))
    # Native gdstk file APIs on Windows may not accept a Unicode path.
    with TemporaryDirectory(prefix="electrode_fixture_") as temporary:
        staged = Path(temporary) / "source.gds"
        library.write_gds(str(staged))
        Path(path).write_bytes(staged.read_bytes())


class RoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = TemporaryDirectory(prefix="electrode_router_tests_")
        cls.root = Path(cls.temporary.name)
        cls.source = cls.root / "input_\u03a9.gds"
        fixture(cls.source)
        cls.input_hash = sha256(cls.source.read_bytes()).hexdigest()
        cls.rules = ProcessRules(electrode_region_radius_um=200, wire_width_um=4,
                                 spacing_um=3, margin_um=2)
        cls.search = RingSettings(optimization_time_limit_s=3)
        cls.basic = run_layout(cls.source, cls.root / "basic", rules=cls.rules, search=cls.search)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_end_to_end_audited_export_and_minimal_artifacts(self):
        result = self.basic
        self.assertGreater(result.electrode_count, 0)
        self.assertEqual(result.summary["status"], "complete")
        self.assertTrue(result.summary["routing"]["integer_polygon_audit"]["passed"])
        self.assertTrue(result.summary["simulation_export"]["passed"])
        self.assertEqual(result.simulation_gds.name, "input_\u03a9_pre_simulation.gds")
        self.assertFalse((result.output_dir / "graph.json.gz").exists())
        self.assertFalse((result.output_dir / "regions.json.gz").exists())
        self.assertFalse(result.summary["capacity_interval"]["model_proven_optimal"])
        self.assertEqual(sha256(self.source.read_bytes()).hexdigest(), self.input_hash)
        for name in result.files:
            self.assertTrue((result.output_dir / name).is_file(), name)
        saved = json.loads((result.output_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["capacity_interval"]["lower_bound"], result.electrode_count)
        self.assertGreaterEqual(saved["actual_total_seconds"], saved["routing"]["timings"]["total_seconds"])

    def test_hard_symmetry_and_secondary_center_objective(self):
        result = run_layout(
            self.source, self.root / "symmetric", rules=self.rules,
            search=RingSettings(optimization_time_limit_s=3, prefer_center=True, device_center_um=(0, 0)),
            symmetry=SymmetrySettings(enabled=True, mode="c4"),
            save_navigation=True, previews=True,
        )
        audit = result.summary["routing"]["integer_polygon_audit"]
        self.assertGreater(result.electrode_count, 0)
        self.assertTrue(audit["symmetry"]["passed"])
        centers = np.asarray(audit["electrode_centers_um"])
        metric = group_metrics(centers, matrices("c4"), np.zeros(2))
        self.assertLessEqual(metric["bottleneck_um"], 0.00200001)
        self.assertTrue(result.summary["routing"]["center_preference"]["enabled"])
        self.assertTrue((result.output_dir / "symmetry_layout.json").exists())
        self.assertTrue((result.output_dir / "graph.json.gz").exists())
        self.assertTrue((result.output_dir / "routing.png").exists())

    def test_units_layer_collision_and_explicit_target(self):
        source = self.root / "millimetre_units.gds"
        fixture(source, unit=1e-3, reserved_layer=True, tagged_target=True)
        result = run_layout(
            source, self.root / "tagged", rules=self.rules,
            search=RingSettings(optimization_time_limit_s=3, target_mode="layer",
                                target_layer=(50, 0), device_center_um=(0, 0)),
        )
        layers = result.summary["routing"]["gds_roundtrip_audit"]["output_layers"]
        self.assertNotEqual(layers["metal_layer"], 20)
        self.assertTrue(result.summary["simulation_export"]["passed"])
        self.assertEqual(result.summary["routing"]["ring_target"]["selection_mode"], "layer")
        self.assertEqual(result.summary["simulation_export"]["network_count"], result.electrode_count)

    def test_existing_outputs_and_invalid_rules_are_rejected(self):
        with self.assertRaises(FileExistsError):
            run_layout(self.source, self.basic.output_dir)
        invalid = self.root / "invalid"
        with self.assertRaises(ValueError):
            run_layout(self.source, invalid, rules=ProcessRules(wire_width_um=-1))
        self.assertFalse(invalid.exists())

    def test_missing_rim_has_diagnostics_and_no_success_summary(self):
        source = self.root / "open.gds"
        library = gdstk.Library()
        library.new_cell("OPEN").add(gdstk.rectangle((-200, -20), (200, 20), layer=10))
        library.write_gds(str(source))
        output = self.root / "missing_rim"
        with self.assertRaisesRegex(ValueError, "outer rim"):
            run_layout(source, output, rules=self.rules)
        self.assertTrue((output / "failure.json").exists())
        self.assertTrue((output / "navigation_diagnostics.json").exists())
        self.assertFalse((output / "summary.json").exists())

    def test_integer_audit_rejects_missing_network(self):
        layers = self.basic.summary["routing"]["gds_roundtrip_audit"]["output_layers"]
        library = gdstk.read_gds(str(self.basic.routing_gds))
        for cell in library.cells:
            cell.remove(*(p for p in list(cell.polygons)
                          if p.layer == layers["metal_layer"] and p.datatype == 1))
        tampered = self.root / "tampered.gds"
        library.write_gds(str(tampered))
        with self.assertRaises(ValueError):
            audit_ring_gds(self.source, tampered, layers, self.rules,
                           settings_for_ring(self.rules, 0.001, self.search),
                           expected_nets=self.basic.electrode_count, search=self.search)

    def test_postprocessing_saved_run_and_hash_binding(self):
        destination = self.root / "second_pre_simulation.gds"
        report = export_simulation_from_run(self.basic.output_dir, destination)
        self.assertTrue(report["passed"])
        with self.assertRaises(FileExistsError):
            export_simulation_from_run(self.basic.output_dir, destination)
        audit_path = self.basic.output_dir / "integer_polygon_audit.json"
        original = audit_path.read_bytes()
        try:
            invalid = json.loads(original)
            invalid["output_sha256"] = "0"*64
            audit_path.write_text(json.dumps(invalid), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "saved integer-grid audit"):
                export_simulation_from_run(self.basic.output_dir, self.root / "refused.gds")
            self.assertFalse((self.root / "refused.gds").exists())
        finally:
            audit_path.write_bytes(original)

    def test_cli_runs_without_web_modules(self):
        output = self.root / "cli"
        process = subprocess.run([
            sys.executable, "-B", "-m", "electrode_router", "route", str(self.source),
            "--output", str(output), "--radius", "200", "--wire-width", "4",
            "--gap", "3", "--margin", "2", "--optimization-seconds", "3", "--no-simulation",
        ], capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertGreater(json.loads(process.stdout)["verified_electrodes"], 0)
        self.assertFalse((output / "simulation_export.json").exists())


class GeometryTests(unittest.TestCase):
    def test_conflict_clique_compression_preserves_all_binary_feasible_sets(self):
        original = {(0, 1), (0, 2), (1, 2), (2, 3), (3, 4)}
        residual, cliques, _ = cover_conflict_edges(5, original)
        for subset in itertools.product((0, 1), repeat=5):
            direct = all(subset[a]+subset[b] <= 1 for a, b in original)
            compressed = (all(subset[a]+subset[b] <= 1 for a, b in residual)
                          and all(sum(subset[i] for i in clique) <= 1 for clique in cliques))
            self.assertEqual(direct, compressed)

    def test_simulation_masks_match_independent_geometry_oracle(self):
        with TemporaryDirectory(prefix="electrode_router_masks_") as temporary:
            root = Path(temporary)
            library = gdstk.Library(unit=1e-6, precision=1e-9)
            cell = library.new_cell("MASK_FIXTURE")
            support = gdstk.boolean(gdstk.rectangle((0, 0), (100, 100)),
                                    gdstk.rectangle((40, 40), (60, 60)), "not", layer=10)
            cell.add(*support, gdstk.rectangle((99, 0), (110, 100), layer=35))
            for network, (x, y) in enumerate(((20, 20), (80, 80)), 1):
                cell.add(gdstk.ellipse((x, y), 6, layer=30, datatype=network),
                         gdstk.ellipse((x, y), 6, layer=20, datatype=network),
                         gdstk.rectangle((x, y-2), (108, y+2), layer=20, datatype=network))
            cell.add(gdstk.rectangle((150, 150), (160, 160), layer=99))
            source, output = root / "masks.gds", root / "masks_pre_simulation.gds"
            library.write_gds(str(source))
            before = sha256(source.read_bytes()).hexdigest()
            report = export_simulation_gds(source, output, {
                "support_layer": [10, 0], "metal_layer": 20,
                "electrode_marker_layer": 30, "ring_target_layer": 35,
            })
            self.assertTrue(report["passed"])
            self.assertEqual(report["layers"]["10/0"]["area_um2"], 10600)
            points = [(20, 20), (80, 80), (105, 50), (50, 50), (30, 20), (10, 10)]
            expected = {10: (True, True, True, False, True, True),
                        20: (True, True, False, False, True, False),
                        30: (False, False, True, False, True, True)}
            actual = gdstk.read_gds(str(output))
            polygons = [p for top in actual.top_level() for p in top.get_polygons()]
            self.assertEqual({(p.layer, p.datatype) for p in polygons}, {(10, 0), (20, 0), (30, 0)})
            for layer in (10, 20, 30):
                shape = unary_union([Polygon(p.points) for p in polygons if p.layer == layer])
                self.assertEqual(tuple(shape.covers(Point(p)) for p in points), expected[layer])
            self.assertEqual(sha256(source.read_bytes()).hexdigest(), before)


if __name__ == "__main__":
    unittest.main()
