"""Chunk tables keep each message's columns and give every chunk a stable id."""

import pandas as pd

from ingestkit.pipeline.steps.chunking.base import chunk_id, chunk_table, wrap
from ingestkit.pipeline.steps.chunking.recursive import RecursiveChunkingConfig

CONFIG = RecursiveChunkingConfig(kind="recursive_chunking", name="chunks")


def test_chunk_id_depends_only_on_the_message_and_the_key():
    assert chunk_id(7, 0) == chunk_id(7, 0)
    assert (
        len({chunk_id(7, 0), chunk_id(7, 1), chunk_id(8, 0), chunk_id(7, "0.0")}) == 4
    )


def test_wrap_cuts_at_whitespace_and_keeps_the_words():
    text = "word " * 20

    pieces = wrap(text.strip(), 23)

    assert all(len(piece) <= 23 for piece in pieces)
    assert " ".join(pieces).split() == text.split()


def test_chunk_table_repeats_the_message_columns_and_drops_a_message_without_chunks():
    table = pd.DataFrame(
        {"id": [10, 11, 12], "text": ["ab", "", "c"], "source": list("xyz")}
    )

    chunks = chunk_table(table, [["a", "b"], [], ["c"]], CONFIG)

    assert chunks["text"].tolist() == ["a", "b", "c"]
    assert chunks["source"].tolist() == ["x", "x", "z"]
    assert chunks["message_id"].tolist() == [10, 10, 12]
    assert chunks["chunk_index"].tolist() == [0, 1, 0]
    assert chunks["id"].tolist() == [chunk_id(10, 0), chunk_id(10, 1), chunk_id(12, 0)]
    assert table["id"].tolist() == [10, 11, 12]
