"""Chunking base: settings every chunking step has, and the table of chunks."""

import textwrap
import uuid
from abc import ABC
from collections.abc import Sequence

from pydantic import Field
lazy import pandas as pd

from ingestkit.pipeline.steps.base import KEEP_OUTPUT_DESCRIPTION, StepConfig

# Fixed, so that a chunk gets the same id in every run.
_ID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_DNS, "ingestkit.chunks")


class ChunkingConfig(StepConfig, ABC):
    """Settings every chunking step has."""

    # The last table whose texts are as they were written.
    keep_output: bool = Field(default=True, description=KEEP_OUTPUT_DESCRIPTION)
    text_column: str = "text"
    id_column: str = Field(
        default="id", description="column that identifies a message before the split"
    )
    message_id_column: str = Field(
        default="message_id",
        description="column that gets the message's id; id_column then holds the "
        "chunk's id, made from the message's id and the chunk's place in it",
    )
    chunk_index_column: str = Field(
        default="chunk_index",
        description="column that gets the chunk's number in its message, from 0; "
        "in hierarchical chunking, among the chunks of its level",
    )


def chunk_id(message_id: object, key: object) -> str:
    """Return the id of a chunk: the same for the same message and `key`."""
    return str(uuid.uuid5(_ID_NAMESPACE, f"{message_id}:{key}"))


def wrap(text: str, max_chunk_chars: int) -> list[str]:
    """Return `text` cut at whitespace into pieces of at most `max_chunk_chars`."""
    if len(text) <= max_chunk_chars:
        return [text]
    return textwrap.wrap(
        text, width=max_chunk_chars, replace_whitespace=False, break_on_hyphens=False
    )


def chunk_table(
    table: pd.DataFrame,
    chunks: Sequence[Sequence[str]],
    config: ChunkingConfig,
    *,
    keys: Sequence[Sequence[object]] | None = None,
) -> pd.DataFrame:
    """Return one row per chunk, each with the other columns of its message.

    Args:
        table: one row per message.
        chunks: the chunks of each message, in the order of `table`; a message
            without chunks leaves no row.
        config: names of the columns read and written.
        keys: what tells the chunks of one message apart in their ids, per chunk;
            None: the chunk's number.
    """
    counts = [len(of_message) for of_message in chunks]
    message_ids = table[config.id_column].repeat(counts).tolist()
    indices = [index for count in counts for index in range(count)]
    flat_keys = (
        indices if keys is None else [k for of_message in keys for k in of_message]
    )
    return table.loc[table.index.repeat(counts)].assign(
        **{
            config.text_column: [
                chunk for of_message in chunks for chunk in of_message
            ],
            config.message_id_column: message_ids,
            config.chunk_index_column: indices,
            config.id_column: [
                chunk_id(message_id, key)
                for message_id, key in zip(message_ids, flat_keys, strict=True)
            ],
        }
    )
