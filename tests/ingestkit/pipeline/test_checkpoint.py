"""A checkpoint names one whole table and the steps that made it."""

import pandas as pd
import pytest
from attrs import asdict

from nuikit.errors import ConfigError

from ingestkit.pipeline import checkpoint
from ingestkit.pipeline.checkpoint import Checkpoint, StepRecord

TABLE = pd.DataFrame({"id": [1, 2]})


def _record(name, **config):
    return StepRecord(
        name=name,
        kind="k",
        config={"name": name, **config},
        rows_in=2,
        rows_out=2,
        duration_s=0.1,
        facts={"n": 1},
    )


def test_a_saved_checkpoint_is_read_back_with_its_table(tmp_path):
    records = [_record("a"), _record("b")]

    checkpoint.save(tmp_path, records, TABLE)
    saved = checkpoint.read(tmp_path)

    assert saved is not None
    assert saved == Checkpoint(steps=tuple(records), table="checkpoints/02_b.parquet")
    pd.testing.assert_frame_equal(checkpoint.read_table(tmp_path, saved), TABLE)


def test_a_new_checkpoint_removes_the_table_of_the_one_before(tmp_path):
    checkpoint.save(tmp_path, [_record("a")], TABLE)
    checkpoint.save(tmp_path, [_record("a"), _record("b")], TABLE)

    assert [p.name for p in (tmp_path / "checkpoints").iterdir()] == ["02_b.parquet"]


def test_the_final_checkpoint_names_the_output_and_leaves_no_other_table(tmp_path):
    checkpoint.save(tmp_path, [_record("a")], TABLE)

    path = checkpoint.save(tmp_path, [_record("a"), _record("b")], TABLE, final=True)

    assert path == tmp_path / "messages.parquet"
    saved = checkpoint.read(tmp_path)
    assert saved is not None
    assert saved.table == "messages.parquet"
    assert list((tmp_path / "checkpoints").iterdir()) == []


def test_a_snapshot_is_the_checkpoint_table_and_outlives_the_next_checkpoint(tmp_path):
    kept = StepRecord(**{**asdict(_record("a")), "snapshot": "snapshots/01_a.parquet"})

    checkpoint.save(tmp_path, [kept], TABLE)
    saved = checkpoint.read(tmp_path)
    checkpoint.save(tmp_path, [kept, _record("b")], TABLE)

    assert saved is not None
    assert saved.table == "snapshots/01_a.parquet"
    assert (tmp_path / "snapshots" / "01_a.parquet").is_file()
    assert checkpoint.snapshot_name(1, "a") == "snapshots/01_a.parquet"


def test_a_directory_without_a_checkpoint_reads_as_none(tmp_path):
    assert checkpoint.read(tmp_path) is None


def test_count_finished_counts_the_steps_that_match_the_first_configured_ones():
    saved = Checkpoint(steps=(_record("a"), _record("b")), table="t")

    assert (
        checkpoint.count_finished(saved, [{"name": "a"}, {"name": "b"}, {"name": "c"}])
        == 2
    )


@pytest.mark.parametrize(
    ("configs", "message"),
    [
        ([{"name": "a"}], "step b is gone"),
        ([{"name": "a"}, {"name": "b", "x": 1}], "other settings"),
        ([{"name": "b"}, {"name": "a"}], "other settings"),
    ],
)
def test_count_finished_refuses_steps_that_changed_since_the_checkpoint(
    configs, message
):
    saved = Checkpoint(steps=(_record("a"), _record("b")), table="t")

    with pytest.raises(ConfigError, match=message):
        checkpoint.count_finished(saved, configs)
