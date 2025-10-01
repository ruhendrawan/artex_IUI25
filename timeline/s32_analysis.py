"""
s32_analysis.py
CLI to run the timeline pipeline and generate charts.
Usage:
  python s32_analysis.py --config ./config.yaml

Outputs:
  - output/intermediate/*.csv
  - output/plots/*.png
"""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from s21x_data_engineering import (
    load_tables, normalize_events, compute_session_zero, add_slider_deltas,
    bin_events, aggregate_per_bin, mean_std_per_user, drop_idle_minutes,
    filter_finished_sessions, filter_sessions_from_file
)
from s12x_settings import get_config

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def plot_series(df: pd.DataFrame, x, y, title, outpath: Path):
    plt.figure()
    plt.plot(df[x], df[y])
    plt.xlabel(x)
    plt.ylabel(y)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


def plot_action_statistics(df: pd.DataFrame, col: str, label: str, outdir: Path, prefix: str = ""):
    stats = df.groupby("time_bin")[col].agg(sum="sum", mean="mean", std="std").reset_index()
    if stats.empty:
        return

    # Sum plot
    plot_series(stats, "time_bin", "sum",
                f"{label} per Minute (Total)", outdir / f"{prefix}{col}_per_minute.png")

    # Mean with std shade
    if stats["mean"].notna().any():
        plt.figure()
        plt.plot(stats["time_bin"], stats["mean"], label="Mean")
        if stats["std"].notna().any():
            lower = stats["mean"] - stats["std"].fillna(0)
            upper = stats["mean"] + stats["std"].fillna(0)
            plt.fill_between(stats["time_bin"], lower, upper, alpha=0.2, label="Std Dev")
        plt.xlabel("time_bin")
        plt.ylabel(col)
        plt.title(f"{label} per Minute (Mean ± Std)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(outdir / f"{prefix}{col}_mean_std_per_minute.png")
        plt.close()


def plot_value_statistics(timeline: pd.DataFrame, col: str, label: str, outdir: Path):
    stats = timeline.groupby("time_bin")[col].agg(mean="mean", std="std").reset_index()
    stats = stats.dropna(subset=["mean"])
    if stats.empty:
        return
    plt.figure()
    plt.plot(stats["time_bin"], stats["mean"], label="Mean value")
    if stats["std"].notna().any():
        lower = stats["mean"] - stats["std"].fillna(0)
        upper = stats["mean"] + stats["std"].fillna(0)
        plt.fill_between(stats["time_bin"], lower, upper, alpha=0.2, label="Std Dev")
    plt.xlabel("time_bin")
    plt.ylabel(label)
    plt.title(f"{label} (Mean ± Std)")
    plt.legend()
    plt.tight_layout()
    safe_name = col.replace("mean_value_", "")
    plt.savefig(outdir / f"{safe_name}_value_mean_std_per_minute.png")
    plt.close()

def run(cfg_path: str):
    cfg = get_config(cfg_path)
    outdir = Path(cfg.output_dir)
    inter = outdir / "intermediate"
    plots = outdir / "plots"
    ensure_dir(inter); ensure_dir(plots)

    # Load data
    tables = load_tables(cfg.sqlite.path, {"event_logs": cfg.csv.event_logs, "user_profiles": cfg.csv.user_profiles})
    ev = normalize_events(tables.event_logs)
    ev, profiles = filter_finished_sessions(ev, tables.user_profiles)
    ev, _, _ = filter_sessions_from_file(ev, profiles, "input/v_user_item_ranks-sliders-2.csv")

    # Compute session time zero
    start_events = cfg.events.get("system_start", ["system:started"])
    ev = compute_session_zero(ev, start_events)
    ev = drop_idle_minutes(ev)

    # Slider deltas
    slider_types = sum(cfg.sliders.values(), [])
    ev = add_slider_deltas(ev, slider_types)

    # Bin
    ev = bin_events(ev, cfg.bin_minutes)

    # Aggregate
    counts_df, sliders_df = aggregate_per_bin(ev, cfg.events, cfg.sliders)
    # Join counts + sliders (per session, per time_bin)
    timeline = pd.merge(counts_df, sliders_df, on=["session_id", "time_bin"], how="outer").fillna(0)
    timeline = timeline.sort_values(["session_id", "time_bin"])

    # Save intermediates
    counts_df.to_csv(inter / "counts_per_bin.csv", index=False)
    sliders_df.to_csv(inter / "sliders_per_bin.csv", index=False)
    timeline.to_csv(inter / "timeline_joined.csv", index=False)

    # Mean & std per user (session)
    stats_df = mean_std_per_user(counts_df)
    stats_df.to_csv(inter / "mean_std_per_session.csv", index=False)

    # --- Plot 5 separate charts (aggregated over sessions) ---
    # Popularity/diversity slider trends (any slider category)
    mean_slider_cols = [c for c in timeline.columns if c.startswith("mean_value_")]
    for col in mean_slider_cols:
        label = col.replace("mean_value_", "").replace("_", " ").title()
        plot_value_statistics(timeline[["time_bin", col]].copy(), col, label, plots)

    # Ratings per minute (all rating actions)
    if "rating" in counts_df.columns:
        plot_action_statistics(counts_df, "rating", "Ratings", plots)

    # Collection add/remove per minute
    cols_to_sum = [c for c in ["collection_add", "collection_remove"] if c in counts_df.columns]
    for c in cols_to_sum:
        plot_action_statistics(counts_df, c, c.replace('_', ' ').title(), plots)

    # Slider changes per minute (any slider category)
    change_cols = [c for c in timeline.columns if c.endswith("_changes")]
    if change_cols:
        for c in change_cols:
            plot_action_statistics(timeline[["time_bin", c]].copy(), c, c.replace('_', ' ').title(), plots)

    # Return small summary text
    return {
        "intermediate": str(inter),
        "plots": str(plots),
        "timeline_rows": int(timeline.shape[0]),
        "sessions": int(timeline["session_id"].nunique())
    }

if __name__ == "__main__":
    CONFIG = "./timeline_project/config.yaml"
    run(CONFIG)
