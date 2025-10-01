# Timeline Project Files Overview

- `s11x_config.py` – Dataclass definitions and loader for the YAML configuration
  shared across scripts.
- `s12x_settings.py` – Thin wrapper exposing `get_config`, resolving the default
  `config.yaml` path.
- `s21x_data_engineering.py` – Core ETL helpers that normalize events, compute
  session timelines, and aggregate per-minute statistics.
- `s31_generate_user_minute_profiles.py` – CLI script that produces per-minute
  CSV exports for each user/session using the data-engineering utilities.
- `s32_analysis.py` – CLI pipeline that generates summary tables and plots from
  the processed event stream.
- `config.yaml` – Default configuration consumed by the scripts (database
  locations, event mappings, and output directories).
  this project.

Update this list whenever new modules or configuration files are added so the
relationships stay clear.
