"""The pipeline runs each step once, also across a run that died."""

import json

import pandas as pd
import pytest

from nuikit.errors import DataError

from ingestkit.pipeline import checkpoint, tables
from ingestkit.pipeline.runner import Pipeline


@pytest.fixture
def pipeline(tmp_path, add_step):
    """Return a function that builds a pipeline of AddSteps over the raw table."""

    def build(*names, **flags):
        steps = [
            add_step(add_step.Config(name=name, **flags.get(name, {})))
            for name in names
        ]
        return Pipeline(steps=steps, input_path=tmp_path / "raw.parquet")

    return build


@pytest.fixture(autouse=True)
def _raw(tmp_path):
    tables.write(pd.DataFrame({"id": [1, 2]}), tmp_path / "raw.parquet")


def test_every_step_runs_in_order_and_the_output_and_metadata_are_written(
    tmp_path, pipeline, add_step
):
    work_dir = tmp_path / "run"

    output = pipeline("a", "b").execute(work_dir)

    assert list(pd.read_parquet(output).columns) == ["id", "a", "b"]
    assert output == work_dir / "messages.parquet"
    metadata = json.loads((work_dir / "metadata" / "etl.json").read_text("utf-8"))
    assert list(metadata["steps"]) == ["a", "b"]
    assert metadata["steps"]["a"] | {"duration_s": 0} == {
        "kind": "add",
        "rows_in": 2,
        "rows_out": 2,
        "duration_s": 0,
        "facts": {"added": "a"},
        "snapshot": None,
    }


def test_a_run_that_died_continues_after_its_last_finished_step(
    tmp_path, pipeline, add_step
):
    work_dir = tmp_path / "run"
    with pytest.raises(RuntimeError, match="boom"):
        pipeline("a", "b", "c", b={"fail": True}).execute(work_dir)
    saved = checkpoint.read(work_dir)
    assert saved is not None
    assert saved.table == "checkpoints/01_a.parquet"
    (tmp_path / "raw.parquet").unlink()  # A resumed run does not read the input.
    add_step.calls.clear()

    with pytest.raises(Exception, match="other settings"):
        pipeline("x", "b", "c").execute(work_dir)
    output = pipeline("a", "b", "c").execute(work_dir)

    assert add_step.calls == ["b", "c"]
    assert list(pd.read_parquet(output).columns) == ["id", "a", "b", "c"]


def test_a_finished_run_resumed_runs_nothing(tmp_path, pipeline, add_step):
    work_dir = tmp_path / "run"
    pipeline("a").execute(work_dir)
    add_step.calls.clear()

    pipeline("a").execute(work_dir)

    assert add_step.calls == []


def test_a_step_that_leaves_no_messages_stops_the_run(tmp_path, pipeline, add_step):
    with pytest.raises(DataError, match="step a leaves no messages"):
        pipeline("a", a={"drop_all": True}).execute(tmp_path / "run")


def test_a_pipeline_without_steps_writes_the_input_as_its_output(
    tmp_path, pipeline, add_step
):
    output = pipeline().execute(tmp_path / "run")

    assert pd.read_parquet(output)["id"].tolist() == [1, 2]


def test_a_step_told_to_keep_its_output_leaves_a_snapshot_that_later_steps_keep(
    tmp_path, pipeline
):
    work_dir = tmp_path / "run"

    pipeline("a", "b", "c", a={"keep_output": True}).execute(work_dir)

    kept = sorted(p.name for p in (work_dir / "snapshots").iterdir())
    assert kept == ["01_a.parquet"]
    assert list(pd.read_parquet(work_dir / "snapshots" / kept[0]).columns) == [
        "id",
        "a",
    ]
    assert list((work_dir / "checkpoints").iterdir()) == []


def test_a_run_resumes_from_a_snapshot_and_keeps_it(tmp_path, pipeline, add_step):
    work_dir = tmp_path / "run"
    flags = {"a": {"keep_output": True}}
    with pytest.raises(RuntimeError, match="boom"):
        pipeline("a", "b", **flags, b={"fail": True}).execute(work_dir)
    add_step.calls.clear()

    pipeline("a", "b", **flags).execute(work_dir)

    assert add_step.calls == ["b"]
    assert (work_dir / "snapshots" / "01_a.parquet").is_file()


def test_keep_input_copies_the_raw_messages_into_a_new_run(tmp_path, add_step):
    step = add_step(add_step.Config(name="a"))
    kept = Pipeline(steps=[step], input_path=tmp_path / "raw.parquet", keep_input=True)

    kept.execute(tmp_path / "run")

    copy = pd.read_parquet(tmp_path / "run" / "snapshots" / "00_input.parquet")
    assert list(copy.columns) == ["id"]
