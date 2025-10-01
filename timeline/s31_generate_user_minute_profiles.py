"""
s31_generate_user_minute_profiles.py
Generate per-minute timelines for ratings and slider positions.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from s21x_data_engineering import (
    load_tables,
    normalize_events,
    compute_session_zero,
    drop_idle_minutes,
    filter_finished_sessions,
    filter_sessions_from_file,
)
from s12x_settings import get_config


def _ensure_output_dirs(base: Path) -> dict[str, Path]:
    base.mkdir(parents=True, exist_ok=True)
    inter = base / "intermediate"
    plots = base / "plots"
    inter.mkdir(exist_ok=True)
    plots.mkdir(exist_ok=True)
    return {"base": base, "inter": inter, "plots": plots}


def _extract_user_metadata(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["session_id", "user_profile", "condition"])

    meta = df.copy()

    # Identify a suitable user identifier column.
    id_candidates: Sequence[str] = (
        "participant_id",
        "user_id",
        "user",
        "id",
    )
    for col in id_candidates:
        if col in meta.columns:
            meta = meta.rename(columns={col: "user_profile"})
            break
    else:
        meta["user_profile"] = meta.get("session_id")

    # Identify study condition column if present.
    cond_candidates: Sequence[str] = (
        "condition",
        "study_condition",
        "experiment_condition",
        "group",
    )
    for col in cond_candidates:
        if col in meta.columns:
            meta = meta.rename(columns={col: "condition"})
            break
    if "condition" not in meta.columns:
        meta["condition"] = None

    # Ensure session identifier.
    if "session_id" not in meta.columns:
        raise ValueError("user_profiles table must contain a 'session_id' column.")

    cols = ["session_id", "user_profile", "condition"]
    return meta[cols].drop_duplicates(subset="session_id")


def _pivot_per_minute(df: pd.DataFrame, value_col: str, agg: str,
                      fill_value) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    pivot = (
        df.groupby(["session_id", "minutes_from_start"])[value_col]
          .agg(agg)
          .unstack(fill_value=fill_value)
          .sort_index(axis=1)
    )
    return pivot


def _forward_fill_positions(pivot: pd.DataFrame) -> pd.DataFrame:
    if pivot.empty:
        return pivot
    return pivot.ffill(axis=1)


def _relabel_minutes(pivot: pd.DataFrame) -> pd.DataFrame:
    if pivot.empty:
        return pivot
    renamed = pivot.copy()
    renamed.columns = [f"minute_{int(c)}" for c in renamed.columns]
    return renamed


def _activity_mask(events: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return pd.DataFrame()
    counts = (
        events.groupby(["session_id", "minutes_from_start"])
              ["event_type"].count()
              .unstack(fill_value=0)
              .sort_index(axis=1)
    )
    counts = _relabel_minutes(counts)
    return counts.gt(0)


def _apply_activity_mask(pivot: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    if pivot.empty or mask.empty:
        return pivot
    mask = mask.reindex(pivot.index).fillna(False)
    mask = mask.reindex(columns=pivot.columns, fill_value=False)
    return pivot.where(mask)


def _sort_minute_columns(pivot: pd.DataFrame) -> pd.DataFrame:
    if pivot.empty:
        return pivot
    cols = sorted(pivot.columns, key=lambda c: int(str(c).split("_")[1]))
    return pivot[cols]


def _write_csv(path: Path, df: pd.DataFrame) -> None:
    df.to_csv(path, index=False)


def main(config_path: Optional[str] = None) -> dict[str, str]:
    cfg = get_config(config_path)
    dirs = _ensure_output_dirs(Path(cfg.output_dir))

    tables = load_tables(cfg.sqlite.path, {
        "event_logs": cfg.csv.event_logs,
        "user_profiles": cfg.csv.user_profiles,
    })
    events = normalize_events(tables.event_logs)
    events, user_profiles = filter_finished_sessions(events, tables.user_profiles)
    events, user_profiles, session_info = filter_sessions_from_file(
        events, user_profiles, "input/v_user_item_ranks-sliders-2.csv"
    )
    events = compute_session_zero(events, cfg.events.get("system_start", ["system:started"]))
    events = drop_idle_minutes(events)

    user_meta = _extract_user_metadata(user_profiles)

    mask = _activity_mask(events)

    # Ratings per minute (total count)
    rating_types: Iterable[str] = cfg.events.get("rating", [])
    rating_events = events[events["event_type"].isin(rating_types)].copy()
    rating_events["count"] = 1
    rating_pivot = _pivot_per_minute(rating_events, "count", agg="sum", fill_value=0)
    rating_pivot = _apply_activity_mask(_relabel_minutes(rating_pivot), mask)
    rating_pivot = _sort_minute_columns(rating_pivot)

    # Popularity slider positions
    pop_types: Iterable[str] = cfg.sliders.get("popularity", [])
    pop_events = events[events["event_type"].isin(pop_types)].copy()
    pop_pivot = _pivot_per_minute(pop_events, "event_value_num", agg="mean", fill_value=np.nan)
    pop_pivot = _forward_fill_positions(pop_pivot)
    pop_pivot = _apply_activity_mask(_relabel_minutes(pop_pivot), mask)
    pop_pivot = _sort_minute_columns(pop_pivot)

    # Diversity slider positions
    div_types: Iterable[str] = cfg.sliders.get("diversity", [])
    div_events = events[events["event_type"].isin(div_types)].copy()
    div_pivot = _pivot_per_minute(div_events, "event_value_num", agg="mean", fill_value=np.nan)
    div_pivot = _forward_fill_positions(div_pivot)
    div_pivot = _apply_activity_mask(_relabel_minutes(div_pivot), mask)
    div_pivot = _sort_minute_columns(div_pivot)

    # All activity counts per minute, grouped by action label from config.events
    activity_frames: list[pd.DataFrame] = []

    def _append_activity_from_frame(name: str, frame: pd.DataFrame) -> None:
        data = frame.copy()
        if data.empty:
            return
        data["count"] = 1
        pivot = _pivot_per_minute(data, "count", agg="sum", fill_value=0)
        if pivot.empty:
            return
        pivot = _apply_activity_mask(_relabel_minutes(pivot), mask)
        pivot = _sort_minute_columns(pivot)
        pivot = pivot.assign(action=name)
        activity_frames.append(pivot.reset_index())

    def _append_activity_from_events(name: str, event_types: Iterable[str]) -> None:
        subset = events[events["event_type"].isin(list(event_types))].copy()
        if subset.empty:
            return
        _append_activity_from_frame(name, subset)

    for action_name, types in cfg.events.items():
        _append_activity_from_events(action_name, types)

    for slider_name, types in cfg.sliders.items():
        _append_activity_from_events(f"slider_{slider_name}", types)

    # Rating value buckets for activity counts
    if not rating_events.empty:
        rating_events_nonan = rating_events.dropna(subset=["event_value_num"])
        rating_buckets = {
            "rate_1": rating_events_nonan[rating_events_nonan["event_value_num"] == 1],
            "rate_2to4": rating_events_nonan[rating_events_nonan["event_value_num"].between(2, 4)],
            "rate_5": rating_events_nonan[rating_events_nonan["event_value_num"] == 5],
        }
        for bucket_name, subset in rating_buckets.items():
            if subset.empty:
                continue
            _append_activity_from_frame(bucket_name, subset)

    if activity_frames:
        activity_df = pd.concat(activity_frames, ignore_index=True, sort=False)
        # let null remain as empty (no activity), do not fill with 0
        # activity_df = activity_df.fillna(0)
        minute_cols = [c for c in activity_df.columns if str(c).startswith("minute_")]
        activity_df = activity_df.merge(user_meta, on="session_id", how="left")
        if session_info is not None:
            extra_cols = [c for c in ("interaction", "move_slider") if c in session_info.columns]
            if extra_cols:
                activity_df = activity_df.merge(
                    session_info[["session_id", *extra_cols]],
                    on="session_id",
                    how="left"
                )
        ordered_cols = ["user_profile", "session_id", "action", "condition"]
        for extra in ("interaction", "move_slider"):
            if extra in activity_df.columns:
                ordered_cols.append(extra)
        ordered_cols.extend(sorted(minute_cols, key=lambda c: int(c.split("_")[1])))
        activity_df = activity_df.reindex(columns=ordered_cols)
    else:
        activity_df = pd.DataFrame()

    outputs = {}
    for name, pivot in (
        ("ratings_per_minute", rating_pivot),
        ("popularity_per_minute", pop_pivot),
        ("diversity_per_minute", div_pivot),
    ):
        if pivot.empty:
            continue
        pivot = _sort_minute_columns(pivot)
        merged = pivot.reset_index().merge(user_meta, on="session_id", how="left")
        cols = ["user_profile", "session_id", "condition"] + [c for c in merged.columns if c.startswith("minute_")]
        merged = merged[cols]
        out_path = dirs["inter"] / f"{name}.csv"
        _write_csv(out_path, merged)
        outputs[name] = str(out_path)

    if not activity_df.empty:
        activity_path = dirs["inter"] / "activity_counts_per_minute.csv"
        _write_csv(activity_path, activity_df)
        outputs["activity_counts_per_minute"] = str(activity_path)

    return outputs


if __name__ == "__main__":
    main()
