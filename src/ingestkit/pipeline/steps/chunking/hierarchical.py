"""`hierarchical_chunking` step: splits texts into chunks, and those again."""

from collections.abc import Sequence
from itertools import pairwise
from typing import Literal, Self

from attrs import define, frozen
from pydantic import Field, PositiveInt, model_validator
lazy import pandas as pd

from ingestkit.pipeline.steps.base import (
    Step,
    StepContext,
    StepFactory,
    StepResult,
    progress,
)
from ingestkit.pipeline.steps.chunking.base import (
    ChunkingConfig,
    chunk_id,
    chunk_table,
)
from ingestkit.pipeline.steps.chunking.recursive import SEPARATORS, split_text


class HierarchicalChunkingConfig(ChunkingConfig):
    """Settings of the `hierarchical_chunking` step."""

    level_chars: list[PositiveInt] = Field(
        default=[2000, 500],
        min_length=2,
        description="characters a chunk may have at each level, from the coarsest; "
        "each level splits the chunks of the one before it",
    )
    separators: list[str] = Field(
        default=SEPARATORS,
        description="where a text may be cut, tried in this order: the next one "
        "only inside a piece that is still too long, and by characters after the "
        "last",
    )
    keep_levels: Literal["all", "leaves"] = Field(
        default="all",
        description="all|leaves; all: a row per chunk of every level, so a text "
        "is in the table once per level; leaves: only the finest level, whose "
        "parent_id then names chunks that are not in the table",
    )
    level_column: str = Field(
        default="chunk_level",
        description="column that gets the chunk's level, 0 for the coarsest",
    )
    parent_id_column: str = Field(
        default="parent_id",
        description="column that gets the id of the chunk one level up that the "
        "chunk is a part of; null at level 0",
    )

    @model_validator(mode="after")
    def _levels_get_finer(self) -> Self:
        sizes = self.level_chars
        if any(finer >= coarser for coarser, finer in pairwise(sizes)):
            raise ValueError(
                f"level_chars {sizes} must get smaller from level to level; "
                "order it from the coarsest"
            )
        return self


@frozen
class Node:
    """One chunk of a message: where it is in the tree of its chunks."""

    text: str
    level: int
    # Number among the chunks of its level in the message, from 0.
    index: int
    # `index` of the chunk one level up; None at level 0.
    parent: int | None


def split_levels(
    text: str, level_chars: Sequence[int], separators: Sequence[str]
) -> list[Node]:
    """Return the chunks of `text` at every level, coarsest level first.

    Level 0 splits the text; each further level splits every chunk of the level
    before it, so the chunks of one parent join back to it.
    """
    nodes = [
        Node(chunk, 0, index, None)
        for index, chunk in enumerate(
            split_text(
                text, max_chars=level_chars[0], overlap_chars=0, separators=separators
            )
        )
    ]
    parents = nodes
    for level, max_chars in enumerate(level_chars[1:], 1):
        children: list[Node] = []
        for parent in parents:
            parts = split_text(
                parent.text, max_chars=max_chars, overlap_chars=0, separators=separators
            )
            children += [
                Node(part, level, len(children) + offset, parent.index)
                for offset, part in enumerate(parts)
            ]
        nodes += children
        parents = children
    return nodes


@StepFactory.register("hierarchical_chunking")  # Outermost: attrs replaces the class.
@define
class HierarchicalChunking(Step[HierarchicalChunkingConfig]):
    """Step that turns each message into rows for its chunks at several sizes."""

    def process(self, table: pd.DataFrame, context: StepContext) -> StepResult:
        config = self.config
        self.check_columns(table, [config.text_column, config.id_column])
        leaf_level = len(config.level_chars) - 1
        trees = [
            [
                node
                for node in split_levels(
                    str(text), config.level_chars, config.separators
                )
                if config.keep_levels == "all" or node.level == leaf_level
            ]
            for text in progress(table[config.text_column], desc=self.name)
        ]
        nodes = [node for tree in trees for node in tree]

        result = chunk_table(
            table,
            [[node.text for node in tree] for tree in trees],
            config,
            keys=[[f"{node.level}.{node.index}" for node in tree] for tree in trees],
        )
        message_ids = result[config.message_id_column].tolist()
        result = result.assign(
            **{
                config.chunk_index_column: [node.index for node in nodes],
                config.level_column: [node.level for node in nodes],
                config.parent_id_column: [
                    None
                    if node.parent is None
                    else chunk_id(message_id, f"{node.level - 1}.{node.parent}")
                    for message_id, node in zip(message_ids, nodes, strict=True)
                ],
            }
        )
        by_level = [
            sum(node.level == level for node in nodes)
            for level in range(leaf_level + 1)
        ]
        return StepResult(result, facts={"chunks_by_level": by_level})
