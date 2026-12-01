"""`recursive_chunking` step: splits texts by size at the coarsest break that fits."""

from collections.abc import Sequence
from typing import Self

from attrs import define
from pydantic import Field, NonNegativeInt, PositiveInt, model_validator
lazy import pandas as pd

from ingestkit.pipeline.steps.base import (
    Step,
    StepContext,
    StepFactory,
    StepResult,
    progress,
)
from ingestkit.pipeline.steps.chunking.base import ChunkingConfig, chunk_table

SEPARATORS = ["\n\n", "\n", ". ", " "]


class RecursiveChunkingConfig(ChunkingConfig):
    """Settings of the `recursive_chunking` step."""

    max_chunk_chars: PositiveInt = Field(
        default=1500, description="a longer text is split"
    )
    overlap_chars: NonNegativeInt = Field(
        default=0,
        description="a chunk starts with the end of the one before it, up to this "
        "many characters and cut where the text was split",
    )
    separators: list[str] = Field(
        default=SEPARATORS,
        description="where a text may be cut, tried in this order: the next one "
        "only inside a piece that is still too long, and by characters after the "
        "last",
    )

    @model_validator(mode="after")
    def _overlap_fits(self) -> Self:
        if self.overlap_chars >= self.max_chunk_chars:
            raise ValueError(
                f"overlap_chars {self.overlap_chars} must be below max_chunk_chars "
                f"{self.max_chunk_chars}; lower the overlap"
            )
        return self


def split_text(
    text: str, *, max_chars: int, overlap_chars: int, separators: Sequence[str]
) -> list[str]:
    """Return the chunks of `text`, each of at most `max_chars`.

    The text is cut at the first separator and neighbouring parts are joined while
    they fit. A part that is too long on its own is cut at the next separator, by
    characters after the last one, and its chunks are not joined with its
    neighbours, so a chunk does not run across a coarser break than it must. With
    an overlap, a chunk starts with the last parts of the one before it, as many as
    fit in `overlap_chars`. Chunks are stripped, and one that is only whitespace is
    left out.
    """
    chunks = _split(
        text, max_chars=max_chars, overlap_chars=overlap_chars, separators=separators
    )
    return [chunk.strip() for chunk in chunks if chunk.strip()]


def _split(
    text: str, *, max_chars: int, overlap_chars: int, separators: Sequence[str]
) -> list[str]:
    """Return `text` in chunks that, without an overlap, join back to it."""
    if len(text) <= max_chars:
        return [text]
    if not separators:
        return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]
    separator, finer = separators[0], separators[1:]
    parts = text.split(separator)
    # The separator stays at the end of the part before it.
    parts = [part + separator for part in parts[:-1]] + [parts[-1]]
    chunks: list[str] = []
    fitting: list[str] = []
    for part in parts:
        if len(part) <= max_chars:
            fitting.append(part)
            continue
        chunks += _join(fitting, max_chars=max_chars, overlap_chars=overlap_chars)
        chunks += _split(
            part, max_chars=max_chars, overlap_chars=overlap_chars, separators=finer
        )
        fitting = []
    return chunks + _join(fitting, max_chars=max_chars, overlap_chars=overlap_chars)


def _join(parts: Sequence[str], *, max_chars: int, overlap_chars: int) -> list[str]:
    """Return `parts` joined into chunks of at most `max_chars`, in order."""
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for part in parts:
        if current and size + len(part) > max_chars:
            chunks.append("".join(current))
            kept: list[str] = []
            kept_size = 0
            for earlier in reversed(current):
                if (
                    kept_size + len(earlier) > overlap_chars
                    or kept_size + len(earlier) + len(part) > max_chars
                ):
                    break
                kept.insert(0, earlier)
                kept_size += len(earlier)
            current, size = kept, kept_size
        current.append(part)
        size += len(part)
    if current:
        chunks.append("".join(current))
    return chunks


@StepFactory.register("recursive_chunking")  # Outermost: attrs replaces the class.
@define
class RecursiveChunking(Step[RecursiveChunkingConfig]):
    """Step that turns each message into one row per chunk of a fixed size."""

    def process(self, table: pd.DataFrame, context: StepContext) -> StepResult:
        config = self.config
        self.check_columns(table, [config.text_column, config.id_column])
        chunks = [
            split_text(
                str(text),
                max_chars=config.max_chunk_chars,
                overlap_chars=config.overlap_chars,
                separators=config.separators,
            )
            for text in progress(table[config.text_column], desc=self.name)
        ]
        counts = [len(of_message) for of_message in chunks]
        facts = {
            "messages_split": sum(count > 1 for count in counts),
            "chunks_per_message": round(sum(counts) / len(counts), 3),
        }
        return StepResult(chunk_table(table, chunks, config), facts=facts)
