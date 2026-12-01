"""Generative base: one LLM answer per distinct text, saved batch by batch."""

from abc import ABC
from collections.abc import Mapping, Sequence
from itertools import batched
from pathlib import Path
from typing import Any, ClassVar

import structlog
from attrs import define
from pydantic import Field, PositiveInt
lazy import pandas as pd

from nuikit.errors import ConfigError, DataError

from ingestkit.pipeline import tables
from ingestkit.pipeline.steps.base import (
    KEEP_OUTPUT_DESCRIPTION,
    Step,
    StepConfig,
    StepContext,
)

log = structlog.stdlib.get_logger()


class GenerativeConfig(StepConfig, ABC):
    """Settings every generative step has."""

    # Slow, and the last table whose generated texts are as the model gave them.
    keep_output: bool = Field(default=True, description=KEEP_OUTPUT_DESCRIPTION)
    text_column: str = "text"
    batch_size: PositiveInt = Field(
        default=2000,
        description="texts answered between two saves; a run that dies loses at "
        "most one batch",
    )
    max_failed_share: float = Field(
        default=0.05,
        ge=0,
        le=1,
        description="the step stops the run when a larger share of the distinct "
        "texts it sent to the model stays without an answer",
    )


def read_answer(answer: Mapping[str, Any] | None, key: str) -> str | None:
    """Return the text the model gave under `key`; None unless it has words."""
    value = answer.get(key) if answer else None
    if isinstance(value, str) and value.strip():
        return value
    return None


@define
class GenerativeStep[C: GenerativeConfig](Step[C], ABC):
    """Step that asks a chat model about texts and keeps what it answered."""

    extra: ClassVar[str | None] = "llm"
    requires: ClassVar[tuple[str, ...]] = ("litellm",)
    uses_llm: ClassVar[bool] = True

    def generate(
        self,
        texts: Sequence[str],
        context: StepContext,
        *,
        system_prompt: str,
        prompt_prefix: str,
        tool: Mapping[str, Any],
        answer_key: str,
    ) -> dict[str, str]:
        """Return the model's answer for each distinct text that got one.

        Answers are saved in the step's folder after every batch, and a text an
        earlier run saved is not sent again.

        Args:
            texts: distinct texts to ask about.
            context: its folder is where the batches are saved and read back.
            system_prompt: what the model is told about every text.
            prompt_prefix: what the user message says before the text.
            tool: function the model must call, in the OpenAI format.
            answer_key: argument of `tool` that holds the answer.

        Raises:
            ConfigError: no LLM is configured.
            DataError: more than `max_failed_share` of `texts` got no answer.
        """
        if context.llm is None:
            raise ConfigError(
                f"step {self.name} calls an LLM and none is configured; set "
                "LLM_MODEL_NAME in .env"
            )
        answers, n_parts = _read_parts(context.work_dir)
        pending = [text for text in texts if text not in answers]
        log.info("texts_generating", n_saved=len(texts) - len(pending), n=len(pending))
        for batch in batched(pending, self.config.batch_size, strict=False):
            replies = context.llm.call_tool(
                [prompt_prefix + text for text in batch],
                system_prompt=system_prompt,
                tool=tool,
            )
            done = {
                text: answer
                for text, reply in zip(batch, replies, strict=True)
                if (answer := read_answer(reply, answer_key)) is not None
            }
            if done:
                part = pd.DataFrame({"text": list(done), "answer": list(done.values())})
                tables.write(part, context.work_dir / f"part-{n_parts:05d}.parquet")
                n_parts += 1
                answers |= done
            log.info("batch_generated", n=len(batch), n_failed=len(batch) - len(done))

        found = {text: answers[text] for text in texts if text in answers}
        n_failed = len(texts) - len(found)
        if texts and n_failed / len(texts) > self.config.max_failed_share:
            raise DataError(
                f"step {self.name}: {n_failed} of {len(texts)} texts got no answer, "
                f"more than max_failed_share {self.config.max_failed_share}; the "
                "others are saved, so resume the run to ask for these again"
            )
        return found


def _read_parts(work_dir: Path) -> tuple[dict[str, str], int]:
    """Return the answers an earlier run saved, and how many files hold them."""
    parts = sorted(work_dir.glob("part-*.parquet"))
    answers: dict[str, str] = {}
    for part in parts:
        saved = pd.read_parquet(part)
        answers |= dict(zip(saved["text"], saved["answer"], strict=True))
    return answers, len(parts)
