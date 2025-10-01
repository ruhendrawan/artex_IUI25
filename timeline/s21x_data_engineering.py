"""
s21x_data_engineering.py
Builds per-session timelines, bins by minutes from session start, and computes aggregates.
Supports SQLite or CSV inputs.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import json
import pandas as pd
import numpy as np
import sqlite3
from datetime import datetime

IDLE_EVENT_TYPES = {
    "profile:show_collected",
    "profile:hide_collected",
    "gallery:explore",
}

@dataclass
class Tables:
    event_logs: pd.DataFrame
    user_profiles: Optional[pd.DataFrame]

def _read_sqlite(path: str) -> Tables:
    con = sqlite3.connect(path)
    try:
        ev = pd.read_sql_query("SELECT id, session_id, event_type, event_data, referer, created_at, updated_at FROM event_logs;", con)
        # Try user_profiles, but it may not exist yet
        try:
            up = pd.read_sql_query("SELECT * FROM user_profiles;", con)
        except Exception:
            up = None
    finally:
        con.close()
    return Tables(event_logs=ev, user_profiles=up)

def _read_csv(event_logs_path: Optional[str], user_profiles_path: Optional[str]) -> Tables:
    if not event_logs_path:
        raise FileNotFoundError("CSV mode requires 'event_logs' path.")
    ev = pd.read_csv(event_logs_path)
    up = pd.read_csv(user_profiles_path) if user_profiles_path and Path(user_profiles_path).exists() else None
    return Tables(event_logs=ev, user_profiles=up)

def load_tables(sqlite_path: str, csv_paths: Dict[str, Optional[str]]) -> Tables:
    if sqlite_path and Path(sqlite_path).exists():
        return _read_sqlite(sqlite_path)
    return _read_csv(csv_paths.get("event_logs"), csv_paths.get("user_profiles"))


def filter_finished_sessions(ev: pd.DataFrame, user_profiles: Optional[pd.DataFrame]) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Restrict events to sessions that completed the study.

    A session is considered finished when ``user_profiles`` contains a non-null
    timestamp in one of the known finish columns (e.g., ``study_finished_at``).
    If no such column exists, the input is returned unchanged.
    """
    if user_profiles is None or user_profiles.empty:
        return ev, user_profiles

    finish_cols = [
        "study_finished_at",
        "use_system_finished_at",
        "system_finished_at",
    ]
    for col in finish_cols:
        if col in user_profiles.columns:
            finish_col = col
            break
    else:
        return ev, user_profiles

    if "session_id" not in user_profiles.columns:
        return ev, user_profiles

    finished_profiles = user_profiles[user_profiles[finish_col].notna()].copy()
    if finished_profiles.empty:
        return ev.iloc[0:0].copy(), finished_profiles

    finished_sessions = finished_profiles["session_id"].dropna().unique().tolist()
    if not finished_sessions:
        return ev.iloc[0:0].copy(), finished_profiles

    filtered_events = ev[ev["session_id"].isin(finished_sessions)].copy()
    return filtered_events, finished_profiles


def filter_sessions_from_file(
    ev: pd.DataFrame,
    user_profiles: Optional[pd.DataFrame],
    path: str
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """Restrict data to sessions listed in the provided CSV file.

    The CSV must contain a ``session_id`` column (with optional BOM prefix).
    If the file is missing or the column is not found, inputs are returned intact.
    """
    if not path or not Path(path).exists():
        return ev, user_profiles, None

    sessions_df = pd.read_csv(path)
    sessions_df.columns = [c.lstrip("\ufeff") for c in sessions_df.columns]
    if "session_id" not in sessions_df.columns:
        return ev, user_profiles, None

    valid_sessions = sessions_df["session_id"].dropna().astype(str).unique().tolist()
    if not valid_sessions:
        empty_profiles = (
            user_profiles.iloc[0:0].copy() if user_profiles is not None else None
        )
        return ev.iloc[0:0].copy(), empty_profiles, sessions_df.iloc[0:0].copy()

    filtered_events = ev[ev["session_id"].isin(valid_sessions)].copy()
    filtered_profiles = None
    if user_profiles is not None:
        filtered_profiles = user_profiles[user_profiles["session_id"].isin(valid_sessions)].copy()
    filtered_sessions = sessions_df[sessions_df["session_id"].isin(valid_sessions)].copy()
    return filtered_events, filtered_profiles, filtered_sessions

def _coerce_datetime(s: pd.Series) -> pd.Series:
    """Safely coerce timestamps without deprecated parser flags."""
    return pd.to_datetime(s, errors="coerce", utc=False)

def normalize_events(ev: pd.DataFrame) -> pd.DataFrame:
    # Ensure required columns exist
    required = {"session_id", "event_type", "event_data", "created_at"}
    missing = required - set(ev.columns)
    if missing:
        raise ValueError(f"Missing columns in event_logs: {missing}")
    df = ev.copy()
    df["created_at"] = _coerce_datetime(df["created_at"])
    # Normalize event_data to numeric when possible
    df["event_value_num"] = pd.to_numeric(df["event_data"], errors="coerce")

    # Attempt to extract numeric values from JSON-encoded payloads when direct coercion failed.
    mask = df["event_value_num"].isna()
    if mask.any():
        def _extract_numeric(value):
            if not isinstance(value, str):
                return np.nan
            text = value.strip()
            if not text:
                return np.nan
            if text.startswith("{") and text.endswith("}"):
                try:
                    payload = json.loads(text)
                    for key in ("value", "rating", "new_value", "newValue", "slider", "amount"):
                        if key in payload:
                            try:
                                return float(payload[key])
                            except (TypeError, ValueError):
                                continue
                except json.JSONDecodeError:
                    return np.nan
            return np.nan

        df.loc[mask, "event_value_num"] = df.loc[mask, "event_data"].apply(_extract_numeric)

    return df

def compute_session_zero(df: pd.DataFrame, start_events: List[str]) -> pd.DataFrame:
    # For each session, find earliest timestamp or system:started if present
    df = df.sort_values(["session_id", "created_at"])
    starts = (
        df[df["event_type"].isin(start_events)]
        .groupby("session_id")["created_at"].min()
        .rename("t0")
    )
    earliest = df.groupby("session_id")["created_at"].min()
    t0 = earliest.combine_first(starts)  # prefer system:started if exists
    t0.name = "t0"
    df = df.join(t0, on="session_id")
    df["minutes_from_start"] = ((df["created_at"] - df["t0"]).dt.total_seconds() // 60).astype("Int64")
    # floors negative/NaT to 0
    df["minutes_from_start"] = df["minutes_from_start"].fillna(0).astype(int)
    return df

def add_slider_deltas(df: pd.DataFrame, slider_types: List[str]) -> pd.DataFrame:
    # For each session and slider event_type, compute delta vs previous value
    df = df.sort_values(["session_id", "created_at"]).copy()
    df["slider_delta"] = np.nan
    mask = df["event_type"].isin(slider_types)
    df.loc[mask, "slider_delta"] = df.loc[mask].groupby(["session_id", "event_type"])["event_value_num"].diff()
    return df

def bin_events(df: pd.DataFrame, bin_minutes: int) -> pd.DataFrame:
    df = df.copy()
    df["time_bin"] = (df["minutes_from_start"] // bin_minutes).astype(int)
    return df


def drop_idle_minutes(df: pd.DataFrame) -> pd.DataFrame:
    """Remove per-session idle minutes and remap minute indices sequentially."""
    if df.empty:
        return df
    df = df.copy()
    active_mask = ~df["event_type"].isin(IDLE_EVENT_TYPES)
    active_counts = (
        df[active_mask]
        .groupby(["session_id", "minutes_from_start"])["event_type"]
        .transform("count")
    )
    active_counts = active_counts.reindex(df.index).fillna(0)
    df = df[active_counts > 0]

    # Determine ordered unique active minutes and map them to sequential indices.
    def _reindex_minutes(group: pd.DataFrame) -> pd.DataFrame:
        ordered = (
            group["minutes_from_start"]
            .drop_duplicates()
            .sort_values()
            .reset_index(drop=True)
        )
        mapping = {orig: new for new, orig in enumerate(ordered.to_list())}
        group["minutes_from_start"] = group["minutes_from_start"].map(mapping)
        return group

    df = df.groupby("session_id", group_keys=False).apply(_reindex_minutes)
    return df

def aggregate_per_bin(
    df: pd.DataFrame,
    mapping: Dict[str, List[str]],
    slider_keys: Dict[str, List[str]]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns:
      counts_df: counts of actions per time_bin per session (wide format)
      sliders_df: mean slider value and number of changes per slider type
    """
    # Action counts per bin
    df["action"] = None
    for name, types in mapping.items():
        df.loc[df["event_type"].isin(types), "action"] = name
    counts = (
        df.dropna(subset=["action"])
          .groupby(["session_id", "time_bin", "action"])["id"].count()
          .rename("count")
          .reset_index()
    )
    counts_df = counts.pivot_table(index=["session_id", "time_bin"], columns="action", values="count", fill_value=0).reset_index()

    # Slider aggregates
    slider_events = []
    for k, types in slider_keys.items():
        for t in types:
            slider_events.append((k, t))
    s = df[df["event_type"].isin([t for _, t in slider_events])].copy()
    if not s.empty:
        s["slider_name"] = s["event_type"].map({t: k for k, t in slider_events})
        sliders_df = (
            s.groupby(["session_id", "time_bin", "slider_name"])
             .agg(mean_value=("event_value_num", "mean"),
                  changes=("slider_delta", lambda x: x.notna().sum()))
             .reset_index()
        )
        sliders_df = sliders_df.pivot_table(index=["session_id", "time_bin"], columns="slider_name", values=["mean_value","changes"], fill_value=0)
        # Flatten MultiIndex columns
        sliders_df.columns = [f"{lvl2}_{lvl1}" for lvl1, lvl2 in sliders_df.columns]
        sliders_df = sliders_df.reset_index()
    else:
        sliders_df = pd.DataFrame(columns=["session_id", "time_bin"])

    return counts_df, sliders_df

def mean_std_per_user(counts_df: pd.DataFrame) -> pd.DataFrame:
    # Compute mean and std dev for all actions per session (user == session_id here)
    metrics = counts_df.drop(columns=["time_bin"]).groupby("session_id").agg(["mean","std"])
    # Flatten
    metrics.columns = [f"{c[0]}_{c[1]}" for c in metrics.columns]
    metrics = metrics.reset_index()
    return metrics
