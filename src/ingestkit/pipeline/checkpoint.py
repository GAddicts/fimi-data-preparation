"""Checkpoint: the steps a run has finished and the table they left."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from attrs import asdict, frozen
lazy import pandas as pd

from nuikit.errors import ConfigError

from ingestkit.pipeline import tables

FILE_NAME = "checkpoint.json"
_TABLES_DIR = "checkpoints"
SNAPSHOTS_DIR = "snapshots"
INPUT_SNAPSHOT = f"{SNAPSHOTS_DIR}/00_input.parquet"
OUTPUT_NAME = "messages.parquet"


@frozen
class StepRecord:
    """One finished step: what it was, and what it did to the table."""

    name: str
    kind: str
    config: dict[str, Any]
    rows_in: int
    rows_out: int
    duration_s: float
    # What the step itself reported; JSON values only.
    facts: dict[str, Any]
    # File that keeps the table after the step, relative to the run directory.
    snapshot: str | None = None


@frozen
class Checkpoint:
    """Finished steps of a run, in order, and the file of the table after them."""

    steps: tuple[StepRecord, ...]
    # Relative to the run directory.
    table: str


def count_finished(checkpoint: Checkpoint, configs: Sequence[dict[str, Any]]) -> int:
    """Return how many of the configured steps `checkpoint` has finished.

    Args:
        checkpoint: what an earlier run left.
        configs: JSON form of the config of each step that runs, in order.

    Raises:
        ConfigError: the finished steps are not the first of `configs`, unchanged.
    """
    for index, record in enumerate(checkpoint.steps):
        if index >= len(configs):
            raise ConfigError(
                f"the checkpoint finished {len(checkpoint.steps)} steps and the "
                f"pipeline has {len(configs)}: step {record.name} is gone; "
                "resume with the recipe the run started with"
            )
        if record.config != configs[index]:
            changed = configs[index].get("name", index)
            raise ConfigError(
                f"step {record.name} finished with other settings than step "
                f"{changed} has now; resume with the settings the run started "
                "with, or start a new run"
            )
    return len(checkpoint.steps)


def snapshot_name(index: int, step_name: str) -> str:
    """Return where the table after step number `index`, from 1, is kept."""
    return f"{SNAPSHOTS_DIR}/{index:02d}_{step_name}.parquet"


def read(work_dir: Path) -> Checkpoint | None:
    """Return the checkpoint of `work_dir`; None when it has none."""
    path = work_dir / FILE_NAME
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return Checkpoint(
        steps=tuple(StepRecord(**record) for record in data["steps"]),
        table=data["table"],
    )


def read_table(work_dir: Path, checkpoint: Checkpoint) -> pd.DataFrame:
    return tables.read(work_dir / checkpoint.table)


def save(
    work_dir: Path,
    records: Sequence[StepRecord],
    table: pd.DataFrame,
    *,
    final: bool = False,
) -> Path:
    """Write `table` and the checkpoint that names it; return the table's path.

    The table is written first and the checkpoint switched to it after, so a run
    that dies in between resumes from the checkpoint before. Tables of earlier
    checkpoints are removed last, except the snapshots: the table of a step whose
    record names a snapshot is written there and stays.

    Args:
        work_dir: directory of the run.
        records: every finished step, in order.
        table: the messages after the last of them.
        final: the pipeline is done, so the table is the run's output.
    """
    if final:
        name = OUTPUT_NAME
    elif records[-1].snapshot:
        name = records[-1].snapshot
    else:
        name = f"{_TABLES_DIR}/{len(records):02d}_{records[-1].name}.parquet"
    path = work_dir / name
    tables.write(table, path)

    payload = {"steps": [asdict(record) for record in records], "table": name}
    partial = work_dir / (FILE_NAME + ".part")
    partial.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    partial.replace(work_dir / FILE_NAME)

    for old in (work_dir / _TABLES_DIR).glob("*.parquet"):
        if old != path:
            old.unlink()
    return path
