"""`hierarchical_chunking` nests chunks: the children of a chunk join back to it."""

import pandas as pd
import pytest
from pydantic import ValidationError

from ingestkit.pipeline.steps.base import StepFactory
from ingestkit.pipeline.steps.chunking.base import chunk_id
from ingestkit.pipeline.steps.chunking.hierarchical import split_levels
from ingestkit.pipeline.steps.chunking.recursive import SEPARATORS

TEXT = "one two three four. five six seven eight. nine ten eleven twelve."


def _step(**settings):
    return StepFactory.from_config(
        {
            "kind": "hierarchical_chunking",
            "name": "chunks",
            "level_chars": [45, 12],
            **settings,
        }
    )


def test_the_children_of_a_chunk_join_back_to_it_and_number_on_across_parents():
    nodes = split_levels(TEXT, [45, 12], SEPARATORS)

    parents = [node for node in nodes if node.level == 0]
    children = [node for node in nodes if node.level == 1]
    assert [parent.text for parent in parents] == [
        "one two three four. five six seven eight.",
        "nine ten eleven twelve.",
    ]
    assert [child.index for child in children] == list(range(len(children)))
    for parent in parents:
        of_parent = [child.text for child in children if child.parent == parent.index]
        assert " ".join(of_parent) == parent.text
    assert all(len(child.text) <= 12 for child in children)


def test_every_level_is_a_row_and_a_child_names_its_parent(context):
    table = pd.DataFrame({"id": [5], "text": [TEXT], "source": ["a"]})

    result = _step().process(table, context)

    chunks = result.table
    parents = chunks[chunks["chunk_level"] == 0]
    children = chunks[chunks["chunk_level"] == 1]
    assert parents["id"].tolist() == [chunk_id(5, "0.0"), chunk_id(5, "0.1")]
    assert [i for i in parents["parent_id"].tolist() if pd.notna(i)] == []
    assert set(children["parent_id"]) == set(parents["id"])
    assert children["chunk_index"].tolist() == list(range(len(children)))
    assert chunks["id"].is_unique
    assert set(chunks["message_id"]) == {5}
    assert result.facts == {"chunks_by_level": [2, len(children)]}


def test_keep_levels_leaves_gives_only_the_finest_chunks_with_the_same_ids(context):
    table = pd.DataFrame({"id": [5], "text": [TEXT]})
    every = _step().process(table, context).table

    leaves = _step(keep_levels="leaves").process(table, context).table

    assert set(leaves["chunk_level"]) == {1}
    assert leaves["id"].tolist() == every[every["chunk_level"] == 1]["id"].tolist()
    assert " ".join(leaves["text"]).split() == TEXT.split()


def test_levels_that_do_not_get_finer_are_refused():
    with pytest.raises(ValidationError, match="must get smaller"):
        _step(level_chars=[100, 100])
