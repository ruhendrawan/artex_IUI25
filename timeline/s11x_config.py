"""
s11x_config.py
Utility to load YAML configuration.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Any
import yaml
from pathlib import Path

@dataclass
class SQLiteConfig:
    path: str

@dataclass
class CSVConfig:
    event_logs: Optional[str] = None
    user_profiles: Optional[str] = None

@dataclass
class TimelineConfig:
    sqlite: SQLiteConfig
    csv: CSVConfig
    bin_minutes: int
    events: Dict[str, List[str]]
    sliders: Dict[str, List[str]]
    event_data_is_numeric: bool
    output_dir: str

def load_config(path: str) -> TimelineConfig:
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    sqlite_cfg = SQLiteConfig(**cfg.get("sqlite", {}))
    csv_cfg = CSVConfig(**cfg.get("csv", {}))
    return TimelineConfig(
        sqlite=sqlite_cfg,
        csv=csv_cfg,
        bin_minutes=int(cfg.get("bin_minutes", 1)),
        events=cfg.get("events", {}),
        sliders=cfg.get("sliders", {}),
        event_data_is_numeric=bool(cfg.get("event_data_is_numeric", True)),
        output_dir=str(cfg.get("output_dir", "./output"))
    )
