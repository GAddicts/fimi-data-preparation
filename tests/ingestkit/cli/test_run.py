"""`ingestkit-run` prepares the messages of its input in a run directory."""

import json

import pandas as pd
import pytest
import structlog
from hydra import compose, initialize_config_dir

from ingestkit import paths
from ingestkit.cli import run


def _run(*overrides):
    with initialize_config_dir(str(paths.CONFIGS_DIR)):
        cfg = compose(config_name="run", overrides=list(overrides))
    run.main(cfg)


@pytest.fixture(autouse=True)
def _runs_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    yield
    # The command binds its run name to every later log line of the process.
    structlog.contextvars.clear_contextvars()


def test_run_writes_its_config_the_prepared_messages_and_what_each_step_did(
    tmp_path, raw_path
):
    _run("run_name=t", f"input.path={raw_path}")

    run_dir = tmp_path / "runs" / "t"
    messages = pd.read_parquet(run_dir / "messages.parquet")
    metadata = json.loads((run_dir / "metadata" / "etl.json").read_text("utf-8"))
    assert (run_dir / "config.yaml").is_file()
    assert sorted(p.name for p in (run_dir / "snapshots").iterdir()) == [
        "00_input.parquet",
        "09_chunks.parquet",
    ]
    assert messages["text"].tolist() == [
        "Prices rose again in the capital this week, officials said.",
        "Harvest: The harvest was good this year,\nfarmers report",
    ]
    assert messages["channel_url"].tolist() == ["t.me/news_md", "t.me/agro"]
    assert messages["message_id"].tolist() == [2, 3]
    assert {"datetime", "source"} <= set(messages.columns)
    assert [metadata["steps"][name]["rows_out"] for name in metadata["steps"]] == [
        6, 5, 5, 4, 3, 3, 3, 3, 3, 3, 3, 3, 2,
    ]  # fmt: skip


def test_a_run_resumed_from_a_checkpoint_gives_the_output_of_an_unbroken_run(
    tmp_path, raw_path
):
    _run("run_name=whole", f"input.path={raw_path}")
    order = "[columns,missing_text,urls,url_source,url_duplicates]"
    _run(
        "run_name=first", f"input.path={raw_path}", f"pipeline.execution_order={order}"
    )
    first = tmp_path / "runs" / "first"
    (first / "checkpoint.json").write_text(
        (first / "checkpoint.json")
        .read_text("utf-8")
        .replace("messages.parquet", "checkpoints/04_url_source.parquet"),
        encoding="utf-8",
    )
    (first / "checkpoints").mkdir(exist_ok=True)
    (first / "messages.parquet").rename(first / "checkpoints" / "04_url_source.parquet")

    _run("run_name=second", f"input.path={raw_path}", f"resume_from={first}")

    pd.testing.assert_frame_equal(
        pd.read_parquet(first / "messages.parquet"),
        pd.read_parquet(tmp_path / "runs" / "whole" / "messages.parquet"),
    )
    assert (tmp_path / "runs" / "second" / "config.yaml").is_file()


def test_a_missing_input_stops_before_a_run_directory_exists(tmp_path):
    with pytest.raises(SystemExit) as exit_info:
        _run("run_name=t", f"input.path={tmp_path / 'none.parquet'}")

    assert exit_info.value.code == 2
    assert not (tmp_path / "runs").exists()
