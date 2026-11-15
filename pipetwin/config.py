"""Explicit assumptions for the initial south-data experiment."""

from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class RunConfig:
    segment_length_m: float = 10.0
    boundary_policy: str = "quarantine"
    inspection_delay_days: float = 0.0
    group_column: str = "group_direction"
    scenario_name: str = "nominal"
    pco2_bar: float = 0.1
    default_temperature_c: float = 30.0
    default_watercut_pct: float = 85.0
    default_velocity_m_s: float = 0.25
    max_hold_days: float = 1.0
    seed: int = 42
    threads: int = 2
    iterations: int = 200
    min_train_rows: int = 20
    state_models: bool = False
    observation_features: bool = False
    experimental_hybrid: bool = False
    experimental_graph: bool = False
    state_radius_segments: int = 1
    state_max_gap_segments: int = 2
    state_wall_tolerance_mm: float = 0.5

    def __post_init__(self):
        if self.experimental_hybrid and not self.state_models:
            raise ValueError("experimental_hybrid requires state_models")
        if self.experimental_graph and not self.experimental_hybrid:
            raise ValueError("experimental_graph requires experimental_hybrid and state_models")
        numeric = [self.segment_length_m, self.inspection_delay_days, self.pco2_bar,
                   self.default_temperature_c, self.default_watercut_pct,
                   self.default_velocity_m_s, self.max_hold_days]
        if not all(math.isfinite(value) for value in numeric):
            raise ValueError("Configuration values must be finite")
        if self.segment_length_m <= 0:
            raise ValueError("segment_length_m must be positive")
        if self.boundary_policy not in {"quarantine", "clamp"}:
            raise ValueError("Unknown boundary policy")
        if self.inspection_delay_days < 0:
            raise ValueError("inspection_delay_days cannot be negative")
        if self.group_column not in {"group_main", "group_direction"}:
            raise ValueError("Unsupported grouping")
        if self.threads < 1 or self.iterations < 1 or self.min_train_rows < 1:
            raise ValueError("CPU limits and minimum support must be positive")
        if self.max_hold_days < 0:
            raise ValueError("max_hold_days cannot be negative")
        if (self.state_radius_segments < 0 or self.state_max_gap_segments < 0
                or not math.isfinite(self.state_wall_tolerance_mm) or self.state_wall_tolerance_mm < 0):
            raise ValueError("Invalid state neighborhood limits")

    def to_dict(self):
        return asdict(self)
