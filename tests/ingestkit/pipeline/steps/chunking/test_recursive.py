"""`recursive_chunking` cuts by size at the coarsest break and loses no text."""

import pandas as pd
import pytest
from pydantic import ValidationError

from ingestkit.pipeline.steps.base import StepFactory
from ingestkit.pipeline.steps.chunking.recursive import SEPARATORS, split_text

TEXT = (
    "First paragraph, one sentence. A second sentence here.\n\n"
    "Second paragraph is a bit longer than the first one. It ends now.\n\n"
    "Third."
)


def _split(text, max_chars, overlap_chars=0):
    return split_text(
        text, max_chars=max_chars, overlap_chars=overlap_chars, separators=SEPARATORS
    )


def test_a_text_is_cut_at_paragraphs_before_sentences_before_words():
    assert _split(TEXT, 70) == [
        "First paragraph, one sentence. A second sentence here.",
        "Second paragraph is a bit longer than the first one. It ends now.",
        "Third.",
    ]
    assert _split(TEXT, 40)[:2] == [
        "First paragraph, one sentence.",
        "A second sentence here.",
    ]


@pytest.mark.parametrize("max_chars", [12, 40, 70])
def test_chunks_without_overlap_keep_every_word_once_and_fit_the_limit(max_chars):
    chunks = _split(TEXT, max_chars)

    assert " ".join(chunks).split() == TEXT.split()
    assert all(len(chunk) <= max_chars for chunk in chunks)


def test_with_an_overlap_a_chunk_starts_with_the_end_of_the_one_before():
    chunks = _split("one two three four five six seven eight", 20, overlap_chars=8)

    assert chunks == ["one two three four", "four five six seven", "seven eight"]
    assert all(len(chunk) <= 20 for chunk in chunks)


def test_a_word_longer_than_a_chunk_is_cut_by_characters():
    assert _split("a" * 25, 10) == ["a" * 10, "a" * 10, "a" * 5]


def test_an_overlap_as_large_as_a_chunk_is_refused():
    with pytest.raises(ValidationError, match="must be below max_chunk_chars"):
        StepFactory.from_config(
            {
                "kind": "recursive_chunking",
                "name": "c",
                "max_chunk_chars": 10,
                "overlap_chars": 10,
            }
        )


def test_each_message_becomes_one_row_per_chunk(context):
    table = pd.DataFrame({"id": [1, 2], "text": [TEXT, "short"]})
    step = StepFactory.from_config(
        {"kind": "recursive_chunking", "name": "c", "max_chunk_chars": 70}
    )

    result = step.process(table, context)

    assert result.table["message_id"].tolist() == [1, 1, 1, 2]
    assert result.table["chunk_index"].tolist() == [0, 1, 2, 0]
    assert result.facts == {"messages_split": 1, "chunks_per_message": 2.0}
