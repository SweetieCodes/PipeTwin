"""Observation-state hypotheses built exclusively from the available past ILI.

The spatial kernel marginalizes a declared location-error scenario. It is not a
learned instrument error distribution or a conservative worst-pit estimator.
Legacy initial_wall/reference_wall and the evaluated target remain untouched.
"""

import numpy as np
import pandas as pd


STATE_FEATURES = [
    "state_reference_wall_mm", "state_raw_min_mm", "state_imputed_mm", "state_wall_mm",
    "state_correction_mm", "state_support", "state_spread_mm", "state_reference_fallback",
    "state_observed", "state_history_loss_fraction", "state_wall_disagreement_mm",
    "state_alignment_shift_m",
]


def add_observation_state(snapshot: pd.DataFrame, assigned: pd.DataFrame,
                          radius_segments=1, max_gap_segments=2, wall_tolerance_mm=0.5,
                          wall_records: pd.DataFrame | None = None, boundary_policy="quarantine"):
    if radius_segments < 0 or max_gap_segments < 0 or wall_tolerance_mm < 0:
        raise ValueError("State neighborhood limits must be nonnegative")
    if snapshot.empty or snapshot["id"].nunique() != 1 or snapshot["example_id"].nunique() != 1:
        raise ValueError("State construction requires one nonempty ID/inspection snapshot")
    output = snapshot.sort_values("segment_id").copy()
    initial = output["initial_wall_mm"].to_numpy(float)
    nominal = output["nominal_wall_mm"].to_numpy(float)
    observed = output["initial_observed"].to_numpy(bool)
    reference = nominal.copy()
    values = np.where(observed, initial, np.nan)
    if output["case"].iloc[0] == "between_ili":
        # Filter clocks/identity before aggregation of any inspected value.
        origin, target = output["origin_date"].iloc[0], output["target_date"].iloc[0]
        source = assigned if wall_records is None else wall_records
        past = source.loc[
            source["id"].eq(output["id"].iloc[0]) & source["inspection_at"].eq(origin)
            & source["inspection_at"].lt(target) & source["available_at"].le(target)
        ].copy()
        if past.empty:
            raise ValueError("State origin inspection is not available")
        if wall_records is not None:
            from .data import assign_segments
            # Coordinate-only adapter: a missing corrosion target must not erase
            # available structural WT. This dummy value is discarded here; it
            # never becomes an observation, model target or training example.
            past["label_mm"] = 0.0
            passport = output[["id", "length_m"]].drop_duplicates()
            past, _ = assign_segments(past, passport, boundary_policy,
                                      float(output["segment_length_m"].max()))
        wall = pd.to_numeric(past["wall_mm"], errors="coerce")
        past["usable_wall"] = wall.where(np.isfinite(wall) & wall.gt(0))
        fallback = past["usable_wall"].median()
        if not np.isfinite(fallback):
            fallback = float(nominal[0])
        wall_by_segment = past.groupby("segment_id")["usable_wall"].median()
        reference = wall_by_segment.reindex(output["segment_id"]).fillna(fallback).to_numpy(float)
    elif output["case"].iloc[0] != "cold_start":
        raise ValueError("Unknown state case")
    # A value above reference is retained as an observation, not silently erased.
    ceiling = np.maximum(reference, np.where(observed, values, reference))
    segments = output["segment_id"].to_numpy(int)
    # Do not jump across an intervening nominal-wall transition (8 -> 10 -> 8).
    blocks = np.cumsum(np.r_[False, (np.abs(np.diff(reference)) > wall_tolerance_mm)
                                      | (np.diff(segments) != 1)])
    imputed, state = reference.copy(), reference.copy()
    support, spread = np.zeros(len(output)), np.zeros(len(output))
    fallback_flags = np.ones(len(output))
    for index, segment in enumerate(segments):
        distance = np.abs(segments - segment)
        same_wall = ((np.abs(reference - reference[index]) <= wall_tolerance_mm)
                     & (blocks == blocks[index]))
        gap_neighbors = observed & same_wall & (distance <= max_gap_segments)
        if observed[index]:
            imputed[index] = values[index]
        elif gap_neighbors.any():
            imputed[index] = np.average(values[gap_neighbors], weights=1 / (1 + distance[gap_neighbors]))
        local = observed & same_wall & (distance <= radius_segments)
        if local.any():
            weights = radius_segments + 1 - distance[local]
            state[index] = np.average(values[local], weights=weights)
            support[index] = int(local.sum())
            spread[index] = np.sqrt(np.average((values[local] - state[index]) ** 2, weights=weights))
            fallback_flags[index] = 0.0
        else:
            state[index] = imputed[index]
            support[index] = int(gap_neighbors.sum())
            fallback_flags[index] = float(not gap_neighbors.any())
            if gap_neighbors.any():
                weights = 1 / (1 + distance[gap_neighbors])
                spread[index] = np.sqrt(np.average(
                    (values[gap_neighbors] - state[index]) ** 2, weights=weights
                ))
    imputed = np.clip(imputed, 0, ceiling)
    state = np.clip(state, 0, ceiling)
    output["state_reference_wall_mm"] = reference
    output["state_raw_min_mm"] = values
    output["state_imputed_mm"] = imputed
    output["state_wall_mm"] = state
    output["state_correction_mm"] = state - initial
    output["state_support"] = support
    output["state_spread_mm"] = spread
    output["state_reference_fallback"] = fallback_flags
    output["state_observed"] = observed.astype(float)
    output["state_history_loss_fraction"] = np.clip((reference - state) / reference, 0, 1)
    output["state_wall_disagreement_mm"] = reference - nominal
    # No verified common landmarks are supplied. Do not infer a shift from y.
    output["state_alignment_shift_m"] = 0.0
    output["state_alignment_status"] = "identity_no_verified_landmarks"
    return output


def state_registry():
    return [{"feature": name, "source": "past available ILI / nominal if cold",
             "availability_rule": "origin < target, report available_at <= target; hidden ILI forbidden",
             "target_inspection_allowed": False, "legacy_model_input": False,
             "interpretation": "fixed observation/position scenario, not measured uncertainty"}
            for name in STATE_FEATURES]
