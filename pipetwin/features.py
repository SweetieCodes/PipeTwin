"""Feature snapshots: target inspection values never enter a model feature."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import RunConfig
from .data import RawData, aggregate_inspection, assign_segments, make_segment_grid
from .physics import ChemistryScenario, integrate_history


STATIC_FEATURES = [
    "nominal_wall_mm", "diameter_mm", "relative_distance", "segment_length_m",
    "height_relative_m", "low_point_m", "abs_slope", "slope_signed",
    "relief_m", "profile_missing", "profile_extrapolated",
]
HISTORY_FEATURES = [
    "initial_wall_mm", "reference_wall_mm", "initial_observed", "prev_count",
    "prev_cluster_count", "prev_area_mm2", "prev_angle_sin", "prev_angle_cos",
    "prev_missing", "prev_min_roll1_mm", "prev_min_roll2_mm", "prev_min_roll5_mm",
    "prev_count_roll1", "prev_count_roll2", "prev_count_roll5",
    "passport_wall_mismatch", "case_code", "age_years",
]
EXPOSURE_FEATURES = [
    "physics_bare_mm", "physics_wet_mm", "physics_slow_mm", "horizon_years",
    "history_coverage", "temperature_coverage", "watercut_mean", "velocity_mean",
    "temperature_mean_c", "observed_days", "missing_days",
]
MODEL_FEATURES = STATIC_FEATURES + HISTORY_FEATURES + EXPOSURE_FEATURES


@dataclass
class PreparedData:
    frame: pd.DataFrame
    examples: pd.DataFrame
    grid: pd.DataFrame
    quarantine: pd.DataFrame
    excluded_examples: pd.DataFrame


def chemistry_scenario(config: RunConfig) -> ChemistryScenario:
    return ChemistryScenario(
        name=config.scenario_name,
        pco2_bar=config.pco2_bar,
        default_temperature_c=config.default_temperature_c,
        default_watercut_pct=config.default_watercut_pct,
        default_velocity_m_s=config.default_velocity_m_s,
    )


def geometry_features(grid: pd.DataFrame, profile: pd.DataFrame) -> pd.DataFrame:
    """Static profile on the passport grid; no inspection coordinates are used."""
    parts = []
    for pipe_id, g in grid.groupby("id", sort=True):
        g = g.sort_values("segment_id").copy()
        p = profile.loc[profile["id"].eq(pipe_id)].dropna(
            subset=["distance_m", "elevation_m"]
        ).sort_values("distance_m")
        g["relative_distance"] = g["center_m"] / g["length_m"]
        g["profile_missing"] = float(p.empty)
        if p.empty:
            for col in ["height_relative_m", "low_point_m", "abs_slope",
                        "slope_signed", "relief_m"]:
                g[col] = np.nan
            g["profile_extrapolated"] = 1.0
        else:
            p = p.groupby("distance_m", as_index=False)["elevation_m"].mean()
            centers = g["center_m"].to_numpy(float)
            z = np.interp(centers, p["distance_m"], p["elevation_m"])
            spacing = float(g["segment_length_m"].max())
            radius = max(1, int(round(100.0 / spacing)))
            local = pd.Series(z).rolling(2 * radius + 1, center=True, min_periods=1)
            g["height_relative_m"] = z - float(p["elevation_m"].iloc[0])
            g["low_point_m"] = np.maximum(local.median().to_numpy() - z, 0)
            g["relief_m"] = (local.max() - local.min()).to_numpy()
            slope = np.gradient(z, centers) if len(z) > 1 else np.zeros(1)
            g["slope_signed"] = slope
            g["abs_slope"] = np.abs(slope)
            g["profile_extrapolated"] = (
                (centers < p["distance_m"].min()) |
                (centers > p["distance_m"].max())
            ).astype(float)
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def build_snapshot(
    raw: RawData,
    assigned: pd.DataFrame,
    geometry: pd.DataFrame,
    pipe_id: str,
    target_date,
    origin_date,
    case: str,
    config: RunConfig,
) -> pd.DataFrame:
    """Build a complete grid using only inspections strictly before target_date.

    For cold_start all inspection-derived features are deliberately disabled.
    origin_date is a measurement date in between_ili, otherwise commissioning.
    """
    target_date, origin_date = pd.Timestamp(target_date), pd.Timestamp(origin_date)
    if target_date <= origin_date:
        raise ValueError("Prediction horizon must be positive")
    if case not in {"cold_start", "between_ili"}:
        raise ValueError("Unknown case")
    g = geometry.loc[geometry["id"].eq(str(pipe_id))].sort_values("segment_id").copy()
    if g.empty:
        raise ValueError(f"Unknown pipe {pipe_id}")
    g = g.reset_index(drop=True)
    nominal = g["nominal_wall_mm"].to_numpy(float)
    g["initial_wall_mm"] = nominal
    g["reference_wall_mm"] = nominal
    g["initial_observed"] = 0.0
    g["prev_missing"] = 1.0
    for col in ["prev_count", "prev_cluster_count", "prev_area_mm2",
                "prev_angle_sin", "prev_angle_cos", "passport_wall_mismatch"]:
        g[col] = 0.0
    if case == "between_ili":
        past = assigned.loc[
            assigned["id"].eq(str(pipe_id))
            & assigned["inspection_at"].eq(origin_date)
            & assigned["inspection_at"].lt(target_date)
            & assigned["available_at"].le(target_date)
        ]
        if past.empty:
            raise ValueError("The requested origin inspection is not available")
        prior = aggregate_inspection(past, geometry, str(pipe_id), origin_date)
        prior = prior.set_index("segment_id").reindex(g["segment_id"])
        known_wall = pd.to_numeric(prior["wall_mm"], errors="coerce")
        known_wall = known_wall.where((known_wall > 0) & np.isfinite(known_wall))
        fallback_wall = known_wall.median()
        if not np.isfinite(fallback_wall):
            fallback_wall = float(nominal[0])
        reference = known_wall.fillna(fallback_wall).to_numpy(float)
        values = prior["label_mm"].to_numpy(float)
        observed = np.isfinite(values)
        g["reference_wall_mm"] = reference
        g["initial_wall_mm"] = np.where(observed, values, reference)
        g["initial_observed"] = observed.astype(float)
        g["prev_missing"] = (~observed).astype(float)
        g["prev_count"] = prior["n_defects"].fillna(0).to_numpy(float)
        g["prev_cluster_count"] = prior["n_clusters"].fillna(0).to_numpy(float)
        g["prev_area_mm2"] = prior["area_mm2"].fillna(0).to_numpy(float)
        angles = np.deg2rad(prior["angle_deg"].to_numpy(float))
        g["prev_angle_sin"] = np.nan_to_num(np.sin(angles))
        g["prev_angle_cos"] = np.nan_to_num(np.cos(angles))
        g["passport_wall_mismatch"] = (np.abs(reference - nominal) > 0.2).astype(float)
    for radius in (1, 2, 5):
        g[f"prev_min_roll{radius}_mm"] = g["initial_wall_mm"].rolling(
            2 * radius + 1, center=True, min_periods=1
        ).mean()
        g[f"prev_count_roll{radius}"] = g["prev_count"].rolling(
            2 * radius + 1, center=True, min_periods=1
        ).mean()
    exposure = integrate_history(
        raw.regime.loc[raw.regime["id"].eq(str(pipe_id))],
        origin_date, target_date, chemistry_scenario(config),
        max_hold_days=config.max_hold_days,
    )
    for key in EXPOSURE_FEATURES:
        g[key] = float(exposure[key])
    g["case_code"] = float(case == "between_ili")
    g["age_years"] = (
        target_date - pd.to_datetime(g["commissioned_at"])
    ).dt.total_seconds() / (365.25 * 86400.0)
    g["case"] = case
    g["origin_date"] = origin_date
    g["target_date"] = target_date
    g["example_id"] = f"{case}/{pipe_id}/{target_date.date().isoformat()}"
    if config.state_models:
        from .state import add_observation_state
        g = add_observation_state(g, assigned, config.state_radius_segments,
                                  config.state_max_gap_segments, config.state_wall_tolerance_mm,
                                  wall_records=raw.vtd, boundary_policy=config.boundary_policy)
    if config.observation_features:
        from .observation import add_observation_features
        g = add_observation_features(g, assigned)
    return g


def prepare_dataset(raw: RawData, config: RunConfig) -> PreparedData:
    grid = make_segment_grid(raw.passport, config.segment_length_m)
    geometry = geometry_features(grid, raw.profile)
    assigned, quarantine = assign_segments(
        raw.vtd, raw.passport, config.boundary_policy, config.segment_length_m
    )
    event_table = raw.vtd[["id", "inspection_at", "available_at"]].drop_duplicates()
    frames, examples, excluded = [], [], []
    valid_clock = (event_table["inspection_at"].notna()
                   & event_table["available_at"].notna()
                   & event_table["available_at"].ge(event_table["inspection_at"]))
    for event in event_table.loc[~valid_clock].itertuples(index=False):
        excluded.append({"id": event.id, "target_date": event.inspection_at,
                         "reason": "invalid_inspection_availability_clock"})
    event_table = event_table.loc[valid_clock]
    for pipe_id, events in event_table.groupby("id", sort=True):
        pipe = raw.passport.loc[raw.passport["id"].eq(pipe_id)]
        if pipe.empty:
            continue
        p = pipe.iloc[0]
        events = events.sort_values("inspection_at")
        for i, event in enumerate(events.itertuples(index=False)):
            target = pd.Timestamp(event.inspection_at)
            if i == 0:
                candidates = [("cold_start", pd.Timestamp(p["commissioned_at"]))]
            else:
                available = events.loc[
                    events["inspection_at"].lt(target)
                    & events["available_at"].le(target)
                ]
                candidates = [] if available.empty else [
                    ("between_ili", pd.Timestamp(available["inspection_at"].max()))
                ]
                if not candidates:
                    excluded.append({"id": pipe_id, "target_date": target,
                                     "reason": "no_available_previous_inspection"})
            for case, origin in candidates:
                if pd.isna(origin) or origin >= target:
                    excluded.append({"id": pipe_id, "target_date": target,
                                     "reason": "invalid_commissioning_chronology"})
                    continue
                try:
                    snapshot = build_snapshot(raw, assigned, geometry, pipe_id,
                                              target, origin, case, config)
                except ValueError as exc:
                    # Data availability problems are explicit; unexpected failures propagate.
                    if "origin inspection is not available" not in str(exc):
                        raise
                    excluded.append({"id": pipe_id, "target_date": target,
                                     "reason": str(exc)})
                    continue
                # Only now is the evaluated inspection opened for target construction.
                truth = aggregate_inspection(assigned, grid, pipe_id, target)
                labels = truth.set_index("segment_id")["label_mm"].reindex(
                    snapshot["segment_id"]
                ).to_numpy(float)
                snapshot["y_true"] = labels
                snapshot["target_observed"] = np.isfinite(labels)
                snapshot["label_available_at"] = pd.Timestamp(event.available_at)
                frames.append(snapshot)
                examples.append({
                    "example_id": snapshot["example_id"].iloc[0], "case": case,
                    "id": pipe_id, "target_date": target, "origin_date": origin,
                    "label_available_at": pd.Timestamp(event.available_at),
                    "group_main": p["group_main"], "group_direction": p["group_direction"],
                    "n_segments": len(snapshot), "n_observed": int(np.isfinite(labels).sum()),
                    "history_coverage": float(snapshot["history_coverage"].iloc[0]),
                })
    if not frames:
        raise ValueError("No valid prediction examples could be constructed")
    frame = pd.concat(frames, ignore_index=True)
    frame = frame.sort_values(["target_date", "case", "id", "segment_id"]).reset_index(drop=True)
    if frame.duplicated(["example_id", "segment_id"]).any():
        raise ValueError("Duplicate example/segment keys")
    return PreparedData(frame, pd.DataFrame(examples), geometry, quarantine,
                        pd.DataFrame(excluded, columns=["id", "target_date", "reason"]))


def feature_registry() -> list[dict]:
    rows = []
    for col in MODEL_FEATURES:
        if col in STATIC_FEATURES:
            source, allowed = "passport/profile (provided static snapshot assumption)", "both"
        elif col.startswith("prev") or col in {"initial_observed", "passport_wall_mismatch"}:
            source, allowed = "previous available ILI; fixed empty/nominal defaults in cold_start", "both"
        elif col in EXPOSURE_FEATURES:
            source, allowed = "regime prefix plus explicit chemistry/gap scenario", "both"
        else:
            source, allowed = "available initial state and prediction dates", "both"
        rows.append({"feature": col, "source": source, "allowed_cases": allowed,
                     "target_inspection_allowed": False,
                     "availability_rule": (
                         "static supplied snapshot; historical availability unverified" if col in STATIC_FEATURES
                         else "event_at < target_date; event_at availability assumed" if col in EXPOSURE_FEATURES
                         else "origin inspection < target_date and available_at <= target_date; nominal if cold"
                     ),
                     "quality_flags": ["profile_missing", "profile_extrapolated"] if col in STATIC_FEATURES
                     else ["history_coverage", "temperature_coverage"] if col in EXPOSURE_FEATURES
                     else ["prev_missing", "passport_wall_mismatch"]})
    return rows
