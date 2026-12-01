"""`semantic_chunking` cuts at topic shifts, keeps every word and stable ids."""

from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from ingestkit.pipeline.steps.base import StepFactory
from ingestkit.pipeline.steps.chunking.semantic import (
    chunk_id,
    chunk_spans,
    split_sentences,
    with_neighbours,
    wrap,
)


def _step(model, **settings):
    step = StepFactory.from_config(
        {
            "kind": "semantic_chunking",
            "name": "chunks",
            "model_name": "fake",
            "model_revision": None,
            **settings,
        }
    )
    cast("Any", step)._model = model
    return step


def test_split_sentences_cuts_after_end_marks_only():
    assert split_sentences("One. Two? Three! Four, five") == [
        "One.",
        "Two?",
        "Three!",
        "Four, five",
    ]


def test_with_neighbours_joins_each_sentence_with_the_ones_beside_it():
    assert with_neighbours(["a", "b", "c"]) == ["a b", "a b c", "b c"]


def test_chunk_spans_cover_every_sentence_once_and_respect_the_limit():
    distances = np.array([0.1, 0.9, 0.1, 0.2, 0.8, 0.1])
    lengths = [10] * 7

    spans = chunk_spans(
        distances, lengths, max_chunk_chars=25, percentile=80, split_within_limit=False
    )

    assert [start for start, _ in spans] == [0, *[end for _, end in spans[:-1]]]
    assert spans[-1][1] == 7
    assert all(sum(lengths[a:b]) + b - a - 1 <= 25 for a, b in spans)


def test_chunk_spans_cut_a_long_text_of_equal_distances_until_it_fits():
    spans = chunk_spans(
        np.full(5, 0.5),
        [10] * 6,
        max_chunk_chars=10,
        percentile=95,
        split_within_limit=False,
    )

    assert spans == [(i, i + 1) for i in range(6)]


def test_chunk_spans_leave_a_text_within_the_limit_whole_unless_told_to_split():
    distances, lengths = np.array([0.1, 0.9, 0.1]), [5] * 4

    whole = chunk_spans(
        distances, lengths, max_chunk_chars=100, percentile=60, split_within_limit=False
    )
    cut = chunk_spans(
        distances, lengths, max_chunk_chars=100, percentile=60, split_within_limit=True
    )

    assert whole == [(0, 4)]
    assert cut == [(0, 2), (2, 4)]


def test_wrap_cuts_at_whitespace_and_keeps_the_words():
    text = "word " * 20

    pieces = wrap(text.strip(), 23)

    assert all(len(piece) <= 23 for piece in pieces)
    assert " ".join(pieces).split() == text.split()


def test_chunk_id_depends_only_on_the_message_and_the_chunk_number():
    assert chunk_id(7, 0) == chunk_id(7, 0)
    assert len({chunk_id(7, 0), chunk_id(7, 1), chunk_id(8, 0)}) == 3


def test_a_long_message_becomes_one_row_per_topic_and_a_short_one_stays(
    context, topic_model
):
    long_text = "I ate an apple. The apple was red. My car is fast. The car is old."
    table = pd.DataFrame(
        {
            "id": [10, 11],
            "text": [long_text, "A short apple. And a car."],
            "source": ["a", "b"],
        }
    )

    result = _step(topic_model, max_chunk_chars=40).process(table, context)

    chunks = result.table
    assert chunks["text"].tolist() == [
        "I ate an apple. The apple was red.",
        "My car is fast. The car is old.",
        "A short apple. And a car.",
    ]
    assert chunks["message_id"].tolist() == [10, 10, 11]
    assert chunks["chunk_index"].tolist() == [0, 1, 0]
    assert chunks["source"].tolist() == ["a", "a", "b"]
    assert chunks["id"].tolist() == [chunk_id(10, 0), chunk_id(10, 1), chunk_id(11, 0)]
    assert result.facts == {"messages_split": 1, "chunks_per_message": 1.5}
    assert table["id"].tolist() == [10, 11]


def test_a_sentence_longer_than_a_chunk_is_wrapped(context, topic_model):
    table = pd.DataFrame({"id": [1], "text": ["apple " * 30]})

    result = _step(topic_model, max_chunk_chars=50).process(table, context)

    assert result.table["text"].str.len().max() <= 50
    assert " ".join(result.table["text"]).split() == ["apple"] * 30


@pytest.mark.parametrize("text", ["No end mark", "One. Two."])
def test_a_text_within_the_limit_is_not_encoded(text, context):
    # Loading the model named "fake" would fail: the step must not need one.
    step = _step(None)

    result = step.process(pd.DataFrame({"id": [1], "text": [text]}), context)

    assert result.table["text"].tolist() == [text]
