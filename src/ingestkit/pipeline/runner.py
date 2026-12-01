"""Pipeline: runs the steps in order, saving a checkpoint after each one."""

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import structlog
from attrs import define
lazy import pandas as pd

from nuikit.errors import DataError

from ingestkit.llm import LLMClient
from ingestkit.pipeline import checkpoint, tables
from ingestkit.pipeline.checkpoint import StepRecord
from ingestkit.pipeline.steps.base import Step, StepContext

log = structlog.stdlib.get_logger()

_METADATA_PATH = Path("metadata") / "etl.json"


@define
class Pipeline:
    """Ordered steps of one run and where its messages come from."""

    steps: Sequence[Step[Any]]
    input_path: Path
    # True: a new run copies its input into the run directory.
    keep_input: bool = False
    llm: LLMClient | None = None

    def execute(self, work_dir: Path) -> Path:
        """Run the steps the checkpoint of `work_dir` has not finished.

        Returns:
            Path of the prepared messages, `messages.parquet` in `work_dir`.
        """
        records, table = self._start(work_dir)
        log.info(
            "pipeline_started",
            n_steps=len(self.steps),
            n_finished=len(records),
            rows=len(table),
        )

        for index, step in enumerate(self.steps[len(records) :], len(records) + 1):
            with structlog.contextvars.bound_contextvars(step=step.name):
                log.info("step_started", index=f"{index}/{len(self.steps)}")
                try:
                    record, table = self._run(step, table, work_dir, index)
                except Exception as e:
                    log.error("step_failed", index=index, error=str(e))
                    raise
                records.append(record)
                checkpoint.save(
                    work_dir, records, table, final=index == len(self.steps)
                )
                _write_metadata(work_dir, records)
                # Its facts are in metadata/etl.json: some are too long for a line.
                log.info(
                    "step_finished",
                    rows=f"{record.rows_in} -> {record.rows_out}",
                    duration_s=record.duration_s,
                )

        output = work_dir / checkpoint.OUTPUT_NAME
        if not output.is_file():
            # No step ran after the input or the checkpoint was read.
            checkpoint.save(work_dir, records, table, final=True)
            _write_metadata(work_dir, records)
        log.info("pipeline_finished", output=str(output), rows=len(table))
        return output

    def _start(self, work_dir: Path) -> tuple[list[StepRecord], pd.DataFrame]:
        """Return the finished steps and their table, or none and the input."""
        saved = checkpoint.read(work_dir)
        if saved is None:
            table = tables.read(self.input_path)
            if self.keep_input:
                tables.write(table, work_dir / checkpoint.INPUT_SNAPSHOT)
            return [], table
        configs = [step.config_json for step in self.steps]
        n_finished = checkpoint.count_finished(saved, configs)
        return list(saved.steps[:n_finished]), checkpoint.read_table(work_dir, saved)

    def _run(
        self, step: Step[Any], table: pd.DataFrame, work_dir: Path, index: int
    ) -> tuple[StepRecord, pd.DataFrame]:
        start_s = time.perf_counter()
        context = StepContext(work_dir=work_dir / "steps" / step.name, llm=self.llm)
        result = step.process(table, context)
        after = result.table.reset_index(drop=True)
        if after.empty:
            raise DataError(
                f"step {step.name} leaves no messages, so the steps after it have "
                "nothing to work on; loosen its settings, or look at the step "
                "before it"
            )
        record = StepRecord(
            name=step.name,
            kind=step.kind,
            config=step.config_json,
            rows_in=len(table),
            rows_out=len(after),
            duration_s=round(time.perf_counter() - start_s, 3),
            facts=dict(result.facts),
            # The table after the last step is the output, which stays anyway.
            snapshot=checkpoint.snapshot_name(index, step.name)
            if step.config.keep_output and index < len(self.steps)
            else None,
        )
        return record, after


def _write_metadata(work_dir: Path, records: Sequence[StepRecord]) -> None:
    path = work_dir / _METADATA_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    reports = {
        record.name: {
            "kind": record.kind,
            "rows_in": record.rows_in,
            "rows_out": record.rows_out,
            "duration_s": record.duration_s,
            "facts": record.facts,
            "snapshot": record.snapshot,
        }
        for record in records
    }
    path.write_text(
        json.dumps({"steps": reports}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
