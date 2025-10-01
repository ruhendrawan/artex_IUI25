"""
s12x_settings.py
Utility helpers to centralize configuration access for timeline scripts.
"""
from __future__ import annotations

from pathlib import Path

from s11x_config import load_config, TimelineConfig

# Default configuration file lives alongside this module.
_DEFAULT_CONFIG = Path(__file__).resolve().parent / "config.yaml"


def get_config(config_path: str | None = None) -> TimelineConfig:
    """Load the timeline configuration used across scripts.

    Parameters
    ----------
    config_path: Optional path override for the YAML configuration.

    Returns
    -------
    TimelineConfig
        Parsed configuration dataclass.
    """
    target = Path(config_path) if config_path else _DEFAULT_CONFIG
    if not target.exists():
        raise FileNotFoundError(f"Config file not found: {target}")
    return load_config(str(target))


__all__ = ["get_config"]
