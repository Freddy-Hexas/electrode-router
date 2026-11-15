"""Physical process constraints, expressed in micrometres."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class ProcessRules:
    electrode_diameter_um: float = 30.0
    minimum_center_spacing_um: float = 70.0
    electrode_region_radius_um: float = 1500.0
    wire_width_um: float = 5.0
    spacing_um: float = 4.0
    margin_um: float = 4.0
    collector_clearance_um: float = 25.0

    def validate(self):
        values=asdict(self)
        for name,value in values.items():
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
                raise ValueError(f'Rule {name} must be finite')
            if value<0 or (value==0 and name not in ('spacing_um','margin_um','minimum_center_spacing_um')):
                raise ValueError(f'Rule {name} must be positive (spacing/margin/center spacing may be zero)')
