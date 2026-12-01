"""The default recipe prepares raw messages end to end, with the real chunking model."""

import pandas as pd
import pytest
from hydra import compose, initialize_config_dir

from ingestkit import paths
from ingestkit.cli import run

pytestmark = pytest.mark.integration

LONG_TEXT = (
    "The central bank raised its key interest rate on Tuesday. Inflation has "
    "stayed above the target for six months. Lenders expect mortgage costs to "
    "climb further. The football club won the national cup on Sunday. The striker "
    "scored twice in the final match. Fans celebrated in the main square all night."
)


def _run(tmp_path, name):
    with initialize_config_dir(str(paths.CONFIGS_DIR)):
        cfg = compose(
            config_name="run",
            overrides=[
                f"run_name={name}",
                "chunking=semantic",
                f"input.path={tmp_path / 'raw.parquet'}",
                "pipeline.steps.split_into_chunks.max_chunk_chars=260",
                "pipeline.steps.split_into_chunks.show_progress=false",
            ],
        )
    run.main(cfg)
    return pd.read_parquet(tmp_path / "runs" / name / "messages.parquet")


def test_a_long_message_is_cut_into_chunks_that_keep_its_words_in_every_run(
    tmp_path, monkeypatch, raw_messages
):
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    raw = raw_messages
    raw.loc[1, "text"] = LONG_TEXT
    raw.to_parquet(tmp_path / "raw.parquet", index=False)

    first, second = _run(tmp_path, "a"), _run(tmp_path, "b")

    chunks = first[first["message_id"] == 2]["text"].tolist()
    assert len(chunks) == 2
    assert all(len(chunk) <= 260 + len("Prices: ") for chunk in chunks)
    assert " ".join(chunk.removeprefix("Prices: ") for chunk in chunks) == LONG_TEXT
    assert first["chunk_index"].tolist() == [0, 1, 0]
    pd.testing.assert_frame_equal(first, second)
