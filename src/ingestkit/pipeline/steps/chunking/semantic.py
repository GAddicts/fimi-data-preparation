"""`semantic_chunking` step: splits long texts where their topic shifts."""

import re
import textwrap
import uuid
from collections.abc import Sequence
from itertools import pairwise
from typing import Any, ClassVar, Literal

import structlog
from attrs import define, field
from pydantic import Field, PositiveInt
lazy import numpy as np
lazy import pandas as pd
lazy from sentence_transformers import SentenceTransformer

from ingestkit.pipeline.steps.base import (
    KEEP_OUTPUT_DESCRIPTION,
    Step,
    StepConfig,
    StepContext,
    StepFactory,
    StepResult,
)

log = structlog.stdlib.get_logger()

_SENTENCE_END = re.compile(r"(?<=[.?!])\s+")
# Fixed, so that a chunk gets the same id in every run.
_ID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_DNS, "ingestkit.chunks")


class SemanticChunkingConfig(StepConfig):
    """Settings of the `semantic_chunking` step."""

    # Slow, and the last table whose texts are as they were written.
    keep_output: bool = Field(default=True, description=KEEP_OUTPUT_DESCRIPTION)
    text_column: str = "text"
    id_column: str = Field(
        default="id", description="column that identifies a message before the split"
    )
    message_id_column: str = Field(
        default="message_id",
        description="column that gets the message's id; id_column then holds the "
        "chunk's id, made from the message's id and the chunk's number",
    )
    chunk_index_column: str = Field(
        default="chunk_index",
        description="column that gets the chunk's number in its message, from 0",
    )
    max_chunk_chars: PositiveInt = Field(
        default=1500, description="characters; a longer text is split"
    )
    breakpoint_percentile: float = Field(
        default=95,
        gt=0,
        lt=100,
        description="a text is cut between the neighbouring sentences whose "
        "distance is above this percentile of the text's distances",
    )
    split_within_limit: bool = Field(
        default=False,
        description="true: a text within max_chunk_chars is also cut where its "
        "topic shifts; false: it stays one chunk",
    )
    model_name: str = Field(description="Hugging Face Hub id, or a local folder")
    model_revision: str | None = Field(
        description="commit of model_name on the Hub; null: the latest, which can "
        "change between runs; set null for a local folder"
    )
    batch_size: PositiveInt = 64
    device: Literal["cpu", "cuda", "mps"] = Field(
        default="cpu", description="cpu|cuda|mps"
    )
    show_progress: bool = True


def split_sentences(text: str) -> list[str]:
    """Return the sentences of `text`: it is cut after `.`, `?` and `!`."""
    return [sentence for sentence in _SENTENCE_END.split(text) if sentence]


def with_neighbours(sentences: Sequence[str]) -> list[str]:
    """Return each sentence joined with the one before and the one after it."""
    return [
        " ".join(sentences[max(0, index - 1) : index + 2])
        for index in range(len(sentences))
    ]


def chunk_spans(
    distances: np.ndarray,
    lengths: Sequence[int],
    *,
    max_chunk_chars: int,
    percentile: float,
    split_within_limit: bool,
) -> list[tuple[int, int]]:
    """Return the chunks of one text as ranges of its sentences.

    A range is cut where the distance between neighbours is above `percentile` of
    the range's distances, and each part that is still too long is cut again the
    same way. A range that is too long and has no distance above the percentile is
    cut at its largest one.

    Args:
        distances: distance between sentence i and i + 1, one fewer than sentences.
        lengths: characters of each sentence.
        max_chunk_chars: characters a chunk may have, the joining spaces included.
        percentile: between 0 and 100.
        split_within_limit: also cut a text that fits in one chunk.

    Returns:
        `(start, end)` pairs in order, `end` exclusive; only a single sentence can
        be longer than `max_chunk_chars`.
    """
    done: list[tuple[int, int]] = []
    pending = [(0, len(lengths), split_within_limit)]
    while pending:
        start, end, always = pending.pop()
        too_long = sum(lengths[start:end]) + end - start - 1 > max_chunk_chars
        if end - start == 1 or not (too_long or always):
            done.append((start, end))
            continue
        inside = distances[start : end - 1]
        cuts = [
            start + int(index) + 1
            for index in np.flatnonzero(inside > np.percentile(inside, percentile))
        ]
        if not cuts and not too_long:
            done.append((start, end))
            continue
        cuts = cuts or [start + int(np.argmax(inside)) + 1]
        pending += [(a, b, False) for a, b in pairwise([start, *cuts, end])]
    return sorted(done)


def wrap(text: str, max_chunk_chars: int) -> list[str]:
    """Return `text` cut at whitespace into pieces of at most `max_chunk_chars`."""
    if len(text) <= max_chunk_chars:
        return [text]
    return textwrap.wrap(
        text, width=max_chunk_chars, replace_whitespace=False, break_on_hyphens=False
    )


def chunk_id(message_id: object, chunk_index: int) -> str:
    """Return the id of a chunk: the same for the same message and number."""
    return str(uuid.uuid5(_ID_NAMESPACE, f"{message_id}:{chunk_index}"))


@StepFactory.register("semantic_chunking")  # Outermost: attrs replaces the class.
@define
class SemanticChunking(Step[SemanticChunkingConfig]):
    """Step that turns each message into one row per chunk of its text."""

    extra: ClassVar[str | None] = "chunking"
    requires: ClassVar[tuple[str, ...]] = ("sentence_transformers",)

    _model: Any = field(default=None, init=False)

    @property
    def model(self) -> SentenceTransformer:
        """The model, loaded on first use."""
        if self._model is None:
            log.info("model_loading", model=self.config.model_name)
            self._model = SentenceTransformer(
                self.config.model_name,
                device=self.config.device,
                revision=self.config.model_revision,
            )
        return self._model

    def process(self, table: pd.DataFrame, context: StepContext) -> StepResult:
        config = self.config
        self.check_columns(table, [config.text_column, config.id_column])
        texts = table[config.text_column].astype(str).tolist()
        sentences = [split_sentences(text) for text in texts]
        to_split = [
            index
            for index, text in enumerate(texts)
            if len(sentences[index]) > 1
            and (config.split_within_limit or len(text) > config.max_chunk_chars)
        ]
        log.info("texts_chunking", n_texts=len(texts), n_to_split=len(to_split))

        chunks = [[text] for text in texts]
        for index, spans in zip(
            to_split, self._spans(sentences, to_split), strict=True
        ):
            parts = sentences[index]
            chunks[index] = [" ".join(parts[start:end]) for start, end in spans]
        # A single sentence can still be longer than a chunk may be.
        chunks = [
            [
                piece
                for chunk in of_text
                for piece in wrap(chunk, config.max_chunk_chars)
            ]
            for of_text in chunks
        ]

        counts = [len(of_text) for of_text in chunks]
        message_ids = table[config.id_column].repeat(counts).tolist()
        indices = [index for count in counts for index in range(count)]
        result = table.loc[table.index.repeat(counts)].assign(
            **{
                config.text_column: [chunk for of_text in chunks for chunk in of_text],
                config.message_id_column: message_ids,
                config.chunk_index_column: indices,
                config.id_column: [
                    chunk_id(message_id, index)
                    for message_id, index in zip(message_ids, indices, strict=True)
                ],
            }
        )
        facts = {
            "messages_split": sum(count > 1 for count in counts),
            "chunks_per_message": round(sum(counts) / len(counts), 3),
        }
        return StepResult(result, facts=facts)

    def _spans(
        self, sentences: Sequence[Sequence[str]], to_split: Sequence[int]
    ) -> list[list[tuple[int, int]]]:
        """Return the chunk ranges of each text of `to_split`, in its order."""
        if not to_split:
            return []
        windows = [w for index in to_split for w in with_neighbours(sentences[index])]
        embeddings = self.model.encode(
            windows,
            batch_size=self.config.batch_size,
            show_progress_bar=self.config.show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        spans: list[list[tuple[int, int]]] = []
        offset = 0
        for index in to_split:
            of_text = embeddings[offset : offset + len(sentences[index])]
            offset += len(of_text)
            # Unit vectors: the cosine distance is one minus the dot product.
            distances = 1 - np.sum(of_text[:-1] * of_text[1:], axis=1)
            spans.append(
                chunk_spans(
                    distances,
                    [len(sentence) for sentence in sentences[index]],
                    max_chunk_chars=self.config.max_chunk_chars,
                    percentile=self.config.breakpoint_percentile,
                    split_within_limit=self.config.split_within_limit,
                )
            )
        return spans
