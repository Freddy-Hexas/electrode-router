"""Geometry-aware electrode placement and routing to existing support rims."""
from .api import LayoutResult, export_simulation_from_run, run_layout
from .distribution_metrics import evaluate_distribution
from .ring_router import RingSettings
from .rules import ProcessRules
from .simulation_export import export_simulation_gds
from .symmetry import SymmetrySettings

__version__ = "0.1.0"
__all__ = [
    "LayoutResult", "ProcessRules", "RingSettings", "SymmetrySettings",
    "evaluate_distribution", "export_simulation_from_run",
    "export_simulation_gds", "run_layout",
]
