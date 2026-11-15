"""Strict forward folds at the example (section/inspection) level.

Segment rows must inherit their example's fold.  Empty training folds are kept:
the caller decides whether to evaluate a prior-only predictor or mark no fit.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import pandas as pd


@dataclass(frozen=True)
class Fold:
    fold_id: str
    protocol: str
    case: str
    cutoff: pd.Timestamp
    train_example_ids: tuple[str, ...]
    test_example_ids: tuple[str, ...]
    held_out_groups: tuple[str, ...]


def _prepare(examples: pd.DataFrame, group_column: str) -> pd.DataFrame:
    required = {
        "example_id", "case", "id", "target_date", "origin_date",
        "label_available_at", group_column,
    }
    missing = required.difference(examples.columns)
    if missing:
        raise ValueError(f"Missing example columns: {sorted(missing)}")
    frame = examples.copy()
    for column in ("example_id", "id", "case", group_column):
        if frame[column].isna().any():
            raise ValueError(f"Missing values in {column}")
        frame[column] = frame[column].astype(str)
        if frame[column].str.strip().eq("").any():
            raise ValueError(f"Empty values in {column}")
    if frame["example_id"].duplicated().any():
        raise ValueError("example_id must be unique")
    if not frame["case"].isin(("cold_start", "between_ili")).all():
        raise ValueError("case must be cold_start or between_ili")
    # UTC-normalized, timezone-naive timestamps make comparisons unambiguous;
    # naive inputs retain their calendar values (the data contract uses UTC).
    for column in ("target_date", "origin_date", "label_available_at"):
        frame[column] = pd.to_datetime(frame[column], errors="raise", utc=True).dt.tz_localize(None)
        if frame[column].isna().any():
            raise ValueError(f"Missing timestamps in {column}")
    if (frame["origin_date"] > frame["target_date"]).any():
        raise ValueError("origin_date must not be after target_date")
    if (frame["label_available_at"] < frame["target_date"]).any():
        raise ValueError("label_available_at must not precede target_date")
    if frame.groupby("id")[group_column].nunique().gt(1).any():
        raise ValueError(f"Each id must have one consistent {group_column}")
    return frame.sort_values("example_id", kind="stable").reset_index(drop=True)


def _timestamp(value) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        raise ValueError("Fold cutoff is missing")
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert("UTC").tz_localize(None)
    return timestamp


def _validate(fold: Fold, frame: pd.DataFrame, group_column: str) -> None:
    if fold.protocol not in ("forward_known", "group_forward_cold"):
        raise ValueError(f"Unknown protocol: {fold.protocol}")
    expected_case = "between_ili" if fold.protocol == "forward_known" else "cold_start"
    if fold.case != expected_case:
        raise ValueError("Fold case does not match its protocol")
    if not fold.test_example_ids:
        raise ValueError("A fold must contain test examples")
    train_ids, test_ids = set(fold.train_example_ids), set(fold.test_example_ids)
    if len(train_ids) != len(fold.train_example_ids) or len(test_ids) != len(fold.test_example_ids):
        raise ValueError("Duplicate example IDs within a fold")
    if train_ids & test_ids:
        raise ValueError("Train and test example IDs overlap")
    known = set(frame["example_id"])
    if (train_ids | test_ids) - known:
        raise ValueError("Fold refers to unknown example IDs")
    cutoff = _timestamp(fold.cutoff)
    train = frame[frame["example_id"].isin(train_ids)]
    test = frame[frame["example_id"].isin(test_ids)]
    if not test["case"].eq(fold.case).all():
        raise ValueError("Wrong test case in fold")
    if not test["target_date"].eq(cutoff).all():
        raise ValueError("Test target_date must equal fold cutoff")
    if not train["label_available_at"].lt(cutoff).all():
        raise ValueError("Training labels must be available strictly before cutoff")
    if fold.protocol == "forward_known":
        if fold.held_out_groups:
            raise ValueError("forward_known must not declare held-out groups")
        # Past examples of the same physical ID are deliberately permitted.
    else:
        held = set(fold.held_out_groups)
        if len(held) != 1 or len(fold.held_out_groups) != 1:
            raise ValueError("group_forward_cold must hold out exactly one group")
        if set(test[group_column]) != held:
            raise ValueError("Test group does not match held_out_groups")
        if train[group_column].isin(held).any():
            raise ValueError("Held-out group appears in training")
        if set(train["id"]) & set(test["id"]):
            raise ValueError("Cold-start test ID appears in training")


def validate_fold(
    fold: Fold, examples: pd.DataFrame, group_column: str = "group_direction"
) -> None:
    """Raise ValueError for temporal/group leakage or an invalid fold contract."""
    _validate(fold, _prepare(examples, group_column), group_column)


def make_folds(
    examples: pd.DataFrame, group_column: str = "group_direction"
) -> list[Fold]:
    """Build known-pipe forward and held-group forward cold-start folds.

    All training cases are eligible if their label is available *strictly*
    before the test target date.  Cold-start folds additionally exclude every
    example in the held-out group, including its earlier between-ILI examples.
    IDs and fold order are deterministic and independent of input row order.
    """
    frame = _prepare(examples, group_column)
    folds: list[Fold] = []
    for cutoff, test in frame[frame["case"].eq("between_ili")].groupby("target_date", sort=True):
        train = frame[frame["label_available_at"].lt(cutoff)]
        folds.append(Fold(
            fold_id=f"forward_known__{cutoff.strftime('%Y%m%dT%H%M%S%f')}",
            protocol="forward_known", case="between_ili", cutoff=cutoff,
            train_example_ids=tuple(train["example_id"]),
            test_example_ids=tuple(test["example_id"]), held_out_groups=(),
        ))
    cold = frame[frame["case"].eq("cold_start")]
    for (group, cutoff), test in cold.groupby([group_column, "target_date"], sort=True):
        train = frame[frame["label_available_at"].lt(cutoff) & frame[group_column].ne(group)]
        group_key = sha256(group.encode("utf-8")).hexdigest()[:16]
        folds.append(Fold(
            fold_id=f"group_forward_cold__{cutoff.strftime('%Y%m%dT%H%M%S%f')}__{group_key}",
            protocol="group_forward_cold", case="cold_start", cutoff=cutoff,
            train_example_ids=tuple(train["example_id"]),
            test_example_ids=tuple(test["example_id"]), held_out_groups=(group,),
        ))
    folds.sort(key=lambda fold: (fold.cutoff, fold.protocol, fold.held_out_groups))
    for fold in folds:
        _validate(fold, frame, group_column)
    return folds
