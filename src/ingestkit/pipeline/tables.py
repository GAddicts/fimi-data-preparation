"""Table files: reading the raw messages and writing tables without torn files."""

from pathlib import Path

lazy import pandas as pd

from nuikit.errors import ConfigError

_READABLE = (".parquet", ".csv")


def check_readable(path: Path) -> None:
    """Raise ConfigError unless `path` is a table this module reads."""
    if not path.exists():
        raise ConfigError(
            f"input {path} does not exist; set input.path to a parquet file, "
            "a folder of parquet files or a CSV file"
        )
    if path.is_dir() and not any(path.glob("*.parquet")):
        raise ConfigError(
            f"input folder {path} holds no parquet file; set input.path to the "
            "folder of the export, or to one file"
        )
    if path.is_file() and path.suffix not in _READABLE:
        raise ConfigError(
            f"input {path} is neither parquet nor CSV; convert it, or set "
            "input.path to a .parquet or .csv file"
        )


def read(path: Path) -> pd.DataFrame:
    """Read a parquet file, a folder of parquet files or a CSV file."""
    if path.suffix == ".csv":
        return pd.read_csv(path)
    return pd.read_parquet(path)


def write(table: pd.DataFrame, path: Path) -> None:
    """Write `table` as parquet so that `path` is whole or absent, never half."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    table.to_parquet(partial, index=False)
    partial.replace(path)
