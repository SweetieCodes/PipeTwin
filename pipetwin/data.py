"""Explicit source schemas and inspection targets, without imputing thickness.

Coordinates use the supplied, already adjusted ``Distance``. Only explicitly
listed source fields enter the model tables. In particular, diagnostic passport
summaries, pressures of uncertain units, and ``pit_corrosion_intensity`` do not.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np
import pandas as pd


_NETWORK = "Данные по протяжённости в структуре сети OISPIPE Паспортизация_"
PASSPORT_SOURCE_COLUMNS = {
    _NETWORK + "ID простого участка трубопровода": "id",
    _NETWORK + "ID основного участка трубопровода": "group_main",
    _NETWORK + "ID направления трубопровода": "group_direction",
    _NETWORK + "L простого участка, км": "length_m",
    "Общие данные_Толщина  стенки по исполнительной доку-ии, мм": "nominal_wall_mm",
    "Общие данные_D, мм": "diameter_mm",
    "Общие данные_Дата ввода": "commissioned_at",
}
PROFILE_SOURCE_COLUMNS = {
    "id": "id", "total_distance": "distance_m", "z": "elevation_m",
}
VTD_SOURCE_COLUMNS = {
    "id": "id",
    "row_id": "row_id",
    "date": "inspection_at",
    "Distance": "distance_m",
    "Wall Thickness": "wall_mm",
    "Residual Wall Thickness": "label_mm",
    "Angle": "angle_deg",
    "Feature Length": "feature_length_mm",
    "Feature Width": "feature_width_mm",
    "Feature Description": "description",
    "Defect Type": "defect_type",
    "is_beyond_pot": "is_beyond_pot",
}
REGIME_SOURCE_COLUMNS = {
    "simple_section_id": "id",
    "calc_date": "event_at",
    "watercut": "watercut_pct",
    "v_liquid_true": "velocity_m_s",
    "v_mix": "mix_velocity_m_s",
    "t_start": "temp_start_c",
    "t_end": "temp_end_c",
    "density_liquid_work": "density_kg_m3",
    "viscosity_liquid_work": "viscosity_pa_s",
    "q": "q_m3_day",
}
SOURCE_FILENAMES = {
    "passport": "pot_south.csv",
    "profile": "altitudes_south.csv",
    "vtd": "vtd_south_train.csv",
    "regime": "tech_mode_for_embedings_with_length_with_temperatures_ids16.csv",
}


@dataclass(frozen=True)
class RawData:
    """Normalized whitelisted sources; no joined or imputed model features."""

    passport: pd.DataFrame
    profile: pd.DataFrame
    vtd: pd.DataFrame
    regime: pd.DataFrame
    notes: tuple[str, ...] = ()
    source_files: dict[str, Path] = field(default_factory=dict)


def _canonical_id(value: object) -> str | None:
    """Read IDs without a float intermediate, including CSV values like 123.0."""
    if pd.isna(value):
        return None
    try:
        number = Decimal(str(value).strip())
    except (InvalidOperation, ValueError):
        return None
    if not number.is_finite() or number < 0 or number != number.to_integral_value():
        return None
    return str(int(number))


def _ids(values: pd.Series) -> pd.Series:
    return values.map(_canonical_id).astype("string")


def _numbers(values: pd.Series) -> pd.Series:
    # Decimal commas occur in passport exports. Zero stays zero, not missing.
    text = values.astype("string").str.strip().str.replace(",", ".", regex=False)
    return pd.to_numeric(text, errors="coerce").astype("float64")


def _dates(values: pd.Series, *, dayfirst: bool = False) -> pd.Series:
    # Keep the supplied naive clock; explicitly zoned inputs normalize to UTC.
    return pd.to_datetime(
        values, format="mixed", errors="coerce", dayfirst=dayfirst, utc=True,
    ).dt.tz_localize(None)


def _require(frame: pd.DataFrame, columns: list[str], name: str) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{name}: missing required columns: {missing}")


def _read_whitelist(path: Path, mapping: dict[str, str]) -> pd.DataFrame:
    # Read identifiers as text, and never retain unapproved fields in memory.
    frame = pd.read_csv(
        path, encoding="utf-8-sig", dtype="string", usecols=lambda c: c in mapping,
    )
    _require(frame, list(mapping), path.name)
    return frame.loc[:, list(mapping)].rename(columns=mapping)


def _validated_passport(passport: pd.DataFrame) -> pd.DataFrame:
    _require(passport, ["id", "length_m"], "passport")
    result = passport.copy()
    result["id"] = _ids(result["id"])
    if result["id"].isna().any():
        raise ValueError("passport contains an invalid or missing integer ID")
    if result["id"].duplicated().any():
        raise ValueError("passport IDs must be unique after normalization")
    result["length_m"] = _numbers(result["length_m"])
    if (~np.isfinite(result["length_m"]) | (result["length_m"] <= 0)).any():
        raise ValueError("passport lengths must be finite and positive")
    return result


def load_data(data_dir: str | Path, inspection_delay_days: float = 0) -> RawData:
    """Load the supplied south CSV schema, preserving questionable observations.

    Zero report delay is an explicit working assumption, not evidence that an
    inspection report was available on its acquisition date. Missing numeric
    inputs remain NaN; uncertain pressure fields and unverified monitoring joins
    are excluded. Feature dimensions retain the source's proposed millimetres.
    """
    delay = float(inspection_delay_days)
    if not np.isfinite(delay) or delay < 0:
        raise ValueError("inspection_delay_days must be finite and nonnegative")
    root = Path(data_dir).resolve()
    paths = {name: root / filename for name, filename in SOURCE_FILENAMES.items()}
    passport = _read_whitelist(paths["passport"], PASSPORT_SOURCE_COLUMNS)
    for column in ("length_m", "nominal_wall_mm", "diameter_mm"):
        passport[column] = _numbers(passport[column])
    passport["length_m"] *= 1000.0  # simple-section length, explicitly km in source
    passport["commissioned_at"] = _dates(passport["commissioned_at"], dayfirst=True)
    passport = _validated_passport(passport)
    for column in ("nominal_wall_mm", "diameter_mm"):
        if (~np.isfinite(passport[column]) | (passport[column] <= 0)).any():
            raise ValueError(f"passport {column} must be finite and positive")

    profile = _read_whitelist(paths["profile"], PROFILE_SOURCE_COLUMNS)
    profile["id"] = _ids(profile["id"])
    for column in ("distance_m", "elevation_m"):
        profile[column] = _numbers(profile[column])
    profile = profile.drop_duplicates().sort_values(
        ["id", "distance_m"], kind="stable", ignore_index=True,
    )

    vtd = _read_whitelist(paths["vtd"], VTD_SOURCE_COLUMNS)
    vtd["id"] = _ids(vtd["id"])
    vtd["row_id"] = vtd["row_id"].astype("string")
    vtd["inspection_at"] = _dates(vtd["inspection_at"])
    vtd["available_at"] = vtd["inspection_at"] + pd.to_timedelta(delay, unit="D")
    for column in ("distance_m", "wall_mm", "label_mm", "angle_deg",
                   "feature_length_mm", "feature_width_mm"):
        vtd[column] = _numbers(vtd[column])
    # 360 and 0 describe the same direction. Invalid angles remain unknown.
    angle = vtd["angle_deg"]
    vtd["angle_deg"] = angle.where(angle.between(0, 360)) % 360
    vtd["is_cluster"] = vtd["description"].str.contains(
        r"кластер|cluster", case=False, na=False,
    ).astype(bool)
    flags = vtd["is_beyond_pot"].str.strip().str.lower()
    flag_map = {"true": True, "false": False, "1": True, "0": False}
    invalid_flags = flags.notna() & ~flags.isin(flag_map)
    if invalid_flags.any():
        raise ValueError("vtd: unrecognized is_beyond_pot flag")
    vtd["is_beyond_pot"] = flags.map(flag_map).fillna(False).astype(bool)
    vtd = vtd.loc[:, [
        "id", "row_id", "inspection_at", "available_at", "distance_m", "wall_mm",
        "label_mm", "angle_deg", "feature_length_mm", "feature_width_mm",
        "description", "defect_type", "is_cluster", "is_beyond_pot",
    ]]

    regime = _read_whitelist(paths["regime"], REGIME_SOURCE_COLUMNS)
    regime["id"] = _ids(regime["id"])
    regime["event_at"] = _dates(regime["event_at"])
    for column in regime.columns.difference(["id", "event_at"]):
        regime[column] = _numbers(regime[column])
    regime = regime.sort_values(["id", "event_at"], kind="stable", ignore_index=True)

    notes = (
        f"inspection available_at assumes acquisition + {delay:g} days",
        "repcorr_south.csv excluded: object mapping and availability unverified",
        "uzt_south.csv excluded: point measurement and passport linkage unresolved",
        "pressure, pit_corrosion_intensity and passport diagnostic summaries excluded",
        "feature lengths/widths retain proposed mm units; confirm before area interpretation",
        "regime units are explicit source assumptions; zero/missing/invalid physics not repaired",
    )
    return RawData(passport, profile, vtd, regime, notes, paths)


def _segment_size(value: float) -> float:
    size = float(value)
    if not np.isfinite(size) or size <= 0:
        raise ValueError("segment_length_m must be finite and positive")
    return size


def make_segment_grid(passport: pd.DataFrame, segment_length_m: float = 10) -> pd.DataFrame:
    """Partition each passport ID into ceil(L / size) segments, including its end."""
    size = _segment_size(segment_length_m)
    passport = _validated_passport(passport)
    geometry = ["segment_id", "start_m", "end_m", "center_m", "segment_length_m"]
    if set(geometry) & set(passport):
        raise ValueError("passport contains reserved segment geometry columns")
    rows = []
    for record in passport.to_dict("records"):
        length = record["length_m"]
        for segment in range(int(np.ceil(length / size))):
            start = segment * size
            end = min((segment + 1) * size, length)
            rows.append({**record, "segment_id": segment, "start_m": start,
                         "end_m": end, "center_m": (start + end) / 2,
                         "segment_length_m": end - start})
    result = pd.DataFrame(rows, columns=[*passport.columns, *geometry])
    result["id"] = result["id"].astype("string")
    result["segment_id"] = result["segment_id"].astype("int64")
    return result


def assign_segments(
    vtd: pd.DataFrame, passport: pd.DataFrame, boundary_policy: str = "quarantine",
    segment_length_m: float = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assign valid inspection records; preserve rejected rows and explicit reasons.

    ``quarantine`` rejects both the source out-of-bounds flag and actual invalid
    coordinates. ``clamp`` only relaxes those boundary checks: it does not repair
    unknown IDs, missing dates, negative/nonfinite labels or invalid coordinates.
    A zero residual thickness remains a valid observed perforation. Values above
    nominal wall and negative *temporal increments* are not discarded here.
    """
    if boundary_policy not in {"quarantine", "clamp"}:
        raise ValueError("boundary_policy must be 'quarantine' or 'clamp'")
    size = _segment_size(segment_length_m)
    passport = _validated_passport(passport)
    _require(vtd, ["id", "distance_m", "label_mm", "inspection_at"], "vtd")
    frame = vtd.copy().reset_index(drop=True)
    frame["id"] = _ids(frame["id"])
    frame["distance_m"] = _numbers(frame["distance_m"])
    frame["label_mm"] = _numbers(frame["label_mm"])
    frame["inspection_at"] = _dates(frame["inspection_at"])
    lengths = frame["id"].map(passport.set_index("id")["length_m"])
    distance = frame["distance_m"].to_numpy(float)
    length = lengths.to_numpy(float, na_value=np.nan)
    finite_distance = np.isfinite(distance)
    # Only machine-scale rounding is tolerated. This is not a positioning fix.
    assigned_distance = np.where(np.isclose(distance, 0, rtol=0, atol=1e-9), 0, distance)
    assigned_distance = np.where(
        np.isclose(assigned_distance, length, rtol=0, atol=1e-9), length, assigned_distance,
    )
    outside = finite_distance & np.isfinite(length) & (
        (assigned_distance < 0) | (assigned_distance > length)
    )
    flags = frame.get("is_beyond_pot", pd.Series(False, index=frame.index))
    flags = flags.astype("string").str.strip().str.lower()
    flag_values = {"true": True, "false": False, "1": True, "0": False}
    invalid_flag = flags.notna() & ~flags.isin(flag_values)
    source_flag = flags.map(flag_values).fillna(False).astype(bool).to_numpy()
    boundary_bad = source_flag | outside
    reason = pd.Series("", index=frame.index, dtype="string")

    def add_reason(mask: object, code: str) -> None:
        nonlocal reason
        mask = pd.Series(mask, index=frame.index).fillna(False).astype(bool)
        reason.loc[mask] = reason.loc[mask].map(lambda old: f"{old};{code}" if old else code)

    add_reason(frame["id"].isna(), "invalid_id")
    add_reason(frame["id"].notna() & lengths.isna(), "unknown_id")
    add_reason(~finite_distance, "invalid_distance")
    add_reason(frame["inspection_at"].isna(), "invalid_inspection_at")
    add_reason(invalid_flag, "invalid_boundary_flag")
    if "available_at" in frame:
        frame["available_at"] = _dates(frame["available_at"])
        add_reason(frame["available_at"].isna(), "invalid_available_at")
        add_reason(frame["available_at"] < frame["inspection_at"], "availability_before_inspection")
    add_reason(~np.isfinite(frame["label_mm"]) | (frame["label_mm"] < 0), "invalid_label")
    if boundary_policy == "quarantine":
        add_reason(source_flag, "source_out_of_bounds")
        add_reason(outside, "outside_length")
    else:
        assigned_distance = np.clip(assigned_distance, 0, length)

    accepted = reason.eq("")
    frame["assigned_distance_m"] = assigned_distance
    frame["segment_id"] = pd.Series(pd.NA, index=frame.index, dtype="Int64")
    if accepted.any():
        pos = np.flatnonzero(accepted.to_numpy())
        indices = np.floor(assigned_distance[pos] / size).astype(np.int64)
        last = np.ceil(length[pos] / size).astype(np.int64) - 1
        frame.loc[accepted, "segment_id"] = np.minimum(indices, last)
    frame["assignment_reason"] = np.where(
        (boundary_policy == "clamp") & boundary_bad, "boundary_clamped", "within_bounds",
    )
    assigned = frame.loc[accepted].copy().reset_index(drop=True)
    assigned["segment_id"] = assigned["segment_id"].astype("int64")
    quarantine = frame.loc[~accepted].copy()
    quarantine["quarantine_reason"] = reason.loc[~accepted]
    return assigned, quarantine.reset_index(drop=True)


def aggregate_inspection(
    assigned: pd.DataFrame, grid: pd.DataFrame, pipe_id: str, inspection_at: object,
) -> pd.DataFrame:
    """Observed minimum per segment for exactly one ID/inspection; no target fill.

    ``wall_mm`` and ``angle_deg`` come from the row supplying the minimum, using
    stable source order for ties. Area sums only noncluster rows with valid
    dimensions, avoiding double counting a cluster and its components; no
    spatial union/deduplication is inferred. Unknown area remains NaN.
    """
    _require(grid, ["id", "segment_id"], "grid")
    _require(assigned, ["id", "inspection_at", "segment_id", "label_mm"], "assigned")
    pid = _canonical_id(pipe_id)
    if pd.isna(pid):
        raise ValueError("pipe_id must be an integer identifier")
    when = _dates(pd.Series([inspection_at])).iloc[0]
    if pd.isna(when):
        raise ValueError("inspection_at must be a valid timestamp")
    result = grid.loc[_ids(grid["id"]).eq(pid)].copy()
    if result.empty:
        raise ValueError(f"pipe_id {pid} is absent from the segment grid")
    if result["segment_id"].duplicated().any():
        raise ValueError("grid contains duplicate segment IDs for pipe_id")
    rows = assigned.loc[
        _ids(assigned["id"]).eq(pid) & _dates(assigned["inspection_at"]).eq(when)
    ].copy()
    rows["label_mm"] = _numbers(rows["label_mm"])
    rows = rows.loc[np.isfinite(rows["label_mm"]) & (rows["label_mm"] >= 0)]
    if not rows["segment_id"].isin(result["segment_id"]).all():
        raise ValueError("assigned segment IDs do not match the supplied grid")
    metrics = []
    for segment, group in rows.groupby("segment_id", sort=True):
        clusters = group.get("is_cluster", pd.Series(False, index=group.index)).fillna(False).astype(bool)
        minimum = group.sort_values("label_mm", kind="stable").iloc[0]
        length = _numbers(group.get("feature_length_mm", pd.Series(np.nan, index=group.index)))
        width = _numbers(group.get("feature_width_mm", pd.Series(np.nan, index=group.index)))
        usable_area = (~clusters) & np.isfinite(length) & np.isfinite(width) & (length >= 0) & (width >= 0)
        metrics.append({
            "segment_id": segment, "label_mm": float(minimum["label_mm"]),
            "wall_mm": minimum.get("wall_mm", np.nan),
            "angle_deg": minimum.get("angle_deg", np.nan),
            "n_records": len(group), "n_clusters": int(clusters.sum()),
            "n_defects": int((~clusters).sum()),
            "area_mm2": (length * width).where(usable_area).sum(min_count=1),
        })
    metric_columns = ["segment_id", "label_mm", "wall_mm", "angle_deg",
                      "n_records", "n_clusters", "n_defects", "area_mm2"]
    overlap = set(metric_columns[1:]) & set(result.columns)
    if overlap:
        raise ValueError(f"grid contains reserved inspection columns: {sorted(overlap)}")
    aggregated = pd.DataFrame(metrics, columns=metric_columns)
    result = result.merge(aggregated, on="segment_id", how="left", validate="one_to_one")
    result["observed"] = result["label_mm"].notna()
    for column in ("n_records", "n_clusters", "n_defects"):
        result[column] = result[column].fillna(0).astype("int64")
    result["inspection_at"] = when
    result["available_at"] = (
        _dates(rows["available_at"]).max() if "available_at" in rows else pd.NaT
    )
    return result.sort_values("segment_id", kind="stable", ignore_index=True)
