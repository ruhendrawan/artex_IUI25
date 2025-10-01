# Project Script Naming

The project uses a two-digit numeric prefix on every Python module under
`project/` in the form `s<M><S>[x]_name.py`:

- `M` – module family identifier (single digit).
- `S` – sequence number within the module family (single digit).
- `x` – optional suffix applied when the file is a library (non-executable).
  Executable scripts (with a `__main__` guard or CLI entry) omit the `x`.

Current module families:

| Module (`M`) | Purpose                         |
|-------------|---------------------------------|
| 1           | Shared configuration helpers    |
| 2           | Data engineering utilities      |
| 3           | Analysis & reporting executables|

Examples:

- `s11x_config.py` → module family 1 (configuration), first library (`x`).
- `s21x_data_engineering.py` → module family 2, first library helper.
- `s31_generate_user_minute_profiles.py` → module family 3, first executable.
- `s32_analysis.py` → module family 3, second executable.

When new files are added, pick the appropriate module digit, increment the
sequence digit within that module, and append `x` only if the file should not
be executed directly.
