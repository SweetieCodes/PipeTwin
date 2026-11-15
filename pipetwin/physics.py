"""Small, explicit physical baselines for interval metal loss.

The de Waard correlation estimates bare CO2 corrosion, not maximum pit depth.
Wetting and low-velocity terms below are declared engineering proxies. Chemistry
in a ``ChemistryScenario`` is assumed, never inferred from gas content/pressure.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear


@dataclass(frozen=True)
class ChemistryScenario:
    """Explicit assumptions used for chemistry and unobserved regime intervals."""

    name: str
    pco2_bar: float
    default_temperature_c: float
    default_watercut_pct: float
    default_velocity_m_s: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("A scenario needs a nonempty name.")
        values = np.asarray(
            [self.pco2_bar, self.default_temperature_c,
             self.default_watercut_pct, self.default_velocity_m_s], dtype=float,
        )
        if not np.isfinite(values).all():
            raise ValueError("Scenario values must be finite.")
        if self.pco2_bar <= 0 or self.default_temperature_c <= -273.15:
            raise ValueError("pCO2 must be positive and temperature above absolute zero.")
        if not 0 <= self.default_watercut_pct <= 100:
            raise ValueError("Scenario watercut must be in percent, between 0 and 100.")
        if self.default_velocity_m_s < 0:
            raise ValueError("Scenario velocity must be nonnegative.")


def de_waard_rate_mm_year(temperature_c, pco2_bar):
    """Bare CO2 corrosion: log10(rate) = 5.8 - 1710/T_K + .67 log10(p_bar).

    Scalars return a float; broadcastable arrays return an ndarray. This is not
    a full NORSOK implementation. A positive pCO2 is an explicit model input.
    """
    temperature, pressure = np.broadcast_arrays(
        np.asarray(temperature_c, dtype=float), np.asarray(pco2_bar, dtype=float)
    )
    if not np.isfinite(temperature).all() or not np.isfinite(pressure).all():
        raise ValueError("Temperature and pCO2 must be finite.")
    kelvin = temperature + 273.15
    if np.any(kelvin <= 0) or np.any(pressure <= 0):
        raise ValueError("Temperature must be above absolute zero and pCO2 positive.")
    rate = np.power(10.0, 5.8 - 1710.0 / kelvin + 0.67 * np.log10(pressure))
    return float(rate) if rate.ndim == 0 else rate


def _timestamp(value, name: str) -> pd.Timestamp:
    result = pd.Timestamp(value)
    if pd.isna(result):
        raise ValueError(f"{name} must be a valid timestamp.")
    return result.tz_localize("UTC") if result.tzinfo is None else result.tz_convert("UTC")


def _numeric(frame: pd.DataFrame, name: str) -> pd.Series:
    if name not in frame:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    return pd.to_numeric(frame[name], errors="coerce").astype(float)


def _regime_values(frame: pd.DataFrame) -> pd.DataFrame:
    start = _numeric(frame, "temp_start_c")
    end = _numeric(frame, "temp_end_c")
    start = start.where(np.isfinite(start) & (start > -273.15))
    end = end.where(np.isfinite(end) & (end > -273.15))
    water = _numeric(frame, "watercut_pct")
    velocity = _numeric(frame, "velocity_m_s")
    return pd.DataFrame({
        "event_at": frame["event_at"],
        "temperature": pd.concat([start, end], axis=1).mean(axis=1),
        "water": water.where(np.isfinite(water) & water.between(0, 100)),
        "velocity": velocity.where(np.isfinite(velocity) & (velocity >= 0)),
    })


def _rate_components(temperature, water, velocity, scenario: ChemistryScenario):
    bare = de_waard_rate_mm_year(temperature, scenario.pco2_bar)
    # Soft saturation at 20% is a declared proxy, not a multiphase wetting law.
    wetting = np.minimum(1.0, np.asarray(water, dtype=float) / 20.0)
    wet = bare * wetting
    slow = wet / (1.0 + np.asarray(velocity, dtype=float) / 0.3)
    return bare, wet, slow


def integrate_history(
    regime: pd.DataFrame,
    t0,
    T,
    scenario: ChemistryScenario,
    max_hold_days: float = 1.0,
) -> dict[str, float]:
    """Integrate one ID's regime over [t0, T), retaining real elapsed time.

    A row is valid until the next row or event_at + max_hold_days, whichever is
    earlier. A pre-t0 row may cover t0 only within that same holding limit.
    Duplicate timestamps are averaged after invalid individual values are made
    missing. All uncovered time and missing inputs use the explicit scenario.
    No row at/after T participates, even in duplicate aggregation or validation.

    history_coverage counts time covered by a regime row, even if a particular
    field is missing. temperature_coverage counts time with valid measured
    temperature. Means include scenario-filled time. At zero horizon, amounts
    and coverages are zero and means equal the scenario defaults. Naive times
    are interpreted on a common UTC axis; callers should normalize source zones.
    """
    begin, finish = _timestamp(t0, "t0"), _timestamp(T, "T")
    if finish < begin:
        raise ValueError("T cannot precede t0.")
    if not np.isfinite(max_hold_days) or max_hold_days < 0:
        raise ValueError("max_hold_days must be finite and nonnegative.")
    days = float((finish - begin) / pd.Timedelta(days=1))
    defaults = np.asarray([
        scenario.default_temperature_c,
        scenario.default_watercut_pct,
        scenario.default_velocity_m_s,
    ], dtype=float)
    default_rates = np.asarray(_rate_components(*defaults, scenario), dtype=float)
    result = {
        "physics_bare_mm": 0.0, "physics_wet_mm": 0.0, "physics_slow_mm": 0.0,
        "horizon_years": days / 365.25, "history_coverage": 0.0,
        "temperature_coverage": 0.0, "watercut_mean": float(defaults[1]),
        "velocity_mean": float(defaults[2]), "temperature_mean_c": float(defaults[0]),
        "observed_days": 0.0, "missing_days": days,
    }
    if days == 0:
        return result
    if not isinstance(regime, pd.DataFrame):
        raise TypeError("regime must be a pandas DataFrame.")

    observed_days = 0.0
    measured_temperature_days = 0.0
    integrated_rates = np.zeros(3, dtype=float)
    integrated_values = np.zeros(3, dtype=float)
    if not regime.empty:
        if "event_at" not in regime:
            raise ValueError("regime needs an event_at column.")
        work = regime.copy()
        work["event_at"] = pd.to_datetime(
            work["event_at"], errors="coerce", utc=True, format="mixed"
        )
        work = work.loc[work["event_at"].notna() & (work["event_at"] < finish)]
        hold = pd.Timedelta(days=float(max_hold_days))
        work = work.loc[work["event_at"] > begin - hold]
        if "id" in work and work["id"].dropna().nunique() > 1:
            raise ValueError("integrate_history expects the history of one ID.")
        if not work.empty and max_hold_days > 0:
            values = _regime_values(work)
            values = values.groupby("event_at", sort=True)[
                ["temperature", "water", "velocity"]
            ].mean()
            events = values.index
            for index, (event, row) in enumerate(values.iterrows()):
                left = max(begin, event)
                right = min(finish, event + hold)
                if index + 1 < len(events):
                    right = min(right, events[index + 1])
                duration = float((right - left) / pd.Timedelta(days=1))
                if duration <= 0:
                    continue
                raw = row.to_numpy(dtype=float)
                present = np.isfinite(raw)
                actual = np.where(present, raw, defaults)
                rates = np.asarray(_rate_components(*actual, scenario), dtype=float)
                integrated_rates += rates * duration / 365.25
                integrated_values += actual * duration
                observed_days += duration
                if present[0]:
                    measured_temperature_days += duration

    # Intervals cannot overlap; clipping here only absorbs floating-point noise.
    observed_days = float(np.clip(observed_days, 0.0, days))
    missing_days = max(0.0, days - observed_days)
    integrated_rates += default_rates * missing_days / 365.25
    means = (integrated_values + defaults * missing_days) / days
    result.update({
        "physics_bare_mm": float(integrated_rates[0]),
        "physics_wet_mm": float(integrated_rates[1]),
        "physics_slow_mm": float(integrated_rates[2]),
        "history_coverage": observed_days / days,
        "temperature_coverage": min(1.0, measured_temperature_days / days),
        "watercut_mean": float(means[1]), "velocity_mean": float(means[2]),
        "temperature_mean_c": float(means[0]),
        "observed_days": observed_days, "missing_days": missing_days,
    })
    return result


class PhysicsRegressor:
    """Nonnegative calibration of integrated physical exposure in millimetres.

    G0 fits one wet-exposure multiplier. G1 additionally fits slow exposure and
    wet exposure times two bounded geometry terms. Geometry scales are q95 of
    positive training values; x/(scale+x) bounds each term in [0,1]. No intercept
    is fitted, so zero exposure causes zero additional damage.

    Before fitting, or with no weighted training data, predict uses an explicit
    uncalibrated unit multiplier on wet exposure. ``describe`` labels that prior.
    """

    def __init__(self, localized: bool = False):
        self.localized = bool(localized)
        self._reset_prior("not_fitted")

    def _reset_prior(self, reason: str) -> None:
        self.feature_names_ = ["wet_exposure"]
        if self.localized:
            self.feature_names_ += ["slow_exposure", "wet_x_low_point", "wet_x_slope"]
        self.coef_ = np.zeros(len(self.feature_names_), dtype=float)
        self.coef_[0] = 1.0
        self.geometry_scales_ = {"low_point_m": 1.0, "abs_slope": 1.0}
        self.fit_status_ = "uncalibrated_prior"
        self.prior_reason_ = reason
        self.n_samples_fit_ = 0
        self.n_weighted_samples_ = 0
        self.negative_observed_damage_rows_ = 0
        self.design_rank_ = 0
        self.weighted_rmse_mm_ = None

    @staticmethod
    def _finite_column(frame: pd.DataFrame, name: str) -> np.ndarray:
        if name not in frame:
            raise ValueError(f"Missing model feature: {name}")
        values = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError(f"{name} must contain finite nonnegative numbers.")
        return values

    @staticmethod
    def _geometry(frame: pd.DataFrame, name: str) -> np.ndarray:
        if name not in frame:
            raise ValueError(f"Missing geometry feature: {name}")
        values = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)
        # Missing profile information contributes no asserted geometric excess.
        return np.where(np.isfinite(values), np.maximum(values, 0.0), 0.0)

    def _design(self, frame: pd.DataFrame) -> np.ndarray:
        wet = self._finite_column(frame, "physics_wet_mm")
        terms = [wet]
        if self.localized:
            terms.append(self._finite_column(frame, "physics_slow_mm"))
            for name in ("low_point_m", "abs_slope"):
                geometry = self._geometry(frame, name)
                terms.append(wet * (geometry / (self.geometry_scales_[name] + geometry)))
        return np.column_stack(terms)

    def fit(self, frame: pd.DataFrame, y, sample_weight=None) -> "PhysicsRegressor":
        self._reset_prior("empty_training_data")
        target = np.asarray(y, dtype=float)
        if target.ndim != 1 or len(target) != len(frame) or not np.isfinite(target).all():
            raise ValueError("y must be a finite one-dimensional target matching frame.")
        weights = np.ones(len(frame), dtype=float) if sample_weight is None else np.asarray(
            sample_weight, dtype=float
        )
        if (weights.ndim != 1 or len(weights) != len(frame)
                or not np.isfinite(weights).all() or np.any(weights < 0)):
            raise ValueError("sample_weight must be finite, nonnegative and match frame.")
        if frame.empty:
            return self
        initial = self._finite_column(frame, "initial_wall_mm")
        damage = initial - target  # Retain negative observed damage from noisy inspections.
        self.n_samples_fit_ = len(frame)
        positive = weights > 0
        self.n_weighted_samples_ = int(positive.sum())
        self.negative_observed_damage_rows_ = int((damage < 0).sum())
        if not positive.any():
            self.prior_reason_ = "all_weights_zero"
            return self
        if self.localized:
            for name in self.geometry_scales_:
                values = self._geometry(frame, name)[positive]
                values = values[values > 0]
                self.geometry_scales_[name] = float(np.quantile(values, 0.95)) if len(values) else 1.0
        design = self._design(frame)
        scale = np.sqrt(weights[positive])
        matrix = design[positive] * scale[:, None]
        response = damage[positive] * scale
        self.design_rank_ = int(np.linalg.matrix_rank(matrix))
        if not np.any(matrix):
            self.prior_reason_ = "no_nonzero_exposure"
            return self
        fitted = lsq_linear(matrix, response, bounds=(0.0, np.inf), method="bvls")
        if not fitted.success or not np.isfinite(fitted.x).all():
            raise RuntimeError(f"Physical calibration failed: {fitted.message}")
        self.coef_ = np.maximum(fitted.x, 0.0)
        self.fit_status_, self.prior_reason_ = "fitted_nnls", None
        residual = matrix @ self.coef_ - response
        self.weighted_rmse_mm_ = float(np.sqrt(np.sum(residual ** 2) / weights.sum()))
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        if frame.empty:
            return np.empty(0, dtype=float)
        initial = self._finite_column(frame, "initial_wall_mm")
        design = self._design(frame)
        with np.errstate(over="ignore"):
            damage = design @ self.coef_
        return np.clip(initial - damage, 0.0, initial)

    def describe(self) -> dict:
        return {
            "model": "localized_physics" if self.localized else "global_physics",
            "localized": self.localized,
            "fit_status": self.fit_status_, "prior_reason": self.prior_reason_,
            "coefficients": dict(zip(self.feature_names_, self.coef_.tolist())),
            "geometry_scales": dict(self.geometry_scales_) if self.localized else {},
            "geometry_transform": "positive_x / (train_positive_q95 + positive_x)",
            "n_fit_rows": self.n_samples_fit_, "n_weighted_rows": self.n_weighted_samples_,
            "negative_observed_damage_rows": self.negative_observed_damage_rows_,
            "design_rank": self.design_rank_, "weighted_rmse_mm": self.weighted_rmse_mm_,
            "units": "exposure and thickness in mm; coefficients dimensionless",
            "limitations": "Effective local loss proxy; not mechanistic pit growth or causal DML.",
        }
