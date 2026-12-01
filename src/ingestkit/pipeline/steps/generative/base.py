"""Generative base: one LLM answer per distinct request, saved batch by batch."""

from abc import ABC
from collections.abc import Mapping, Sequence
from itertools import batched
from pathlib import Path
from typing import Any, ClassVar

import structlog
from attrs import define
from pydantic import Field, PositiveInt, field_validator
lazy import pandas as pd
lazy from tqdm import tqdm

from nuikit.errors import ConfigError, DataError

from ingestkit.llm import Prompt
from ingestkit.pipeline import tables
from ingestkit.pipeline.steps.base import (
    KEEP_OUTPUT_DESCRIPTION,
    Step,
    StepConfig,
    StepContext,
)
from ingestkit.pipeline.steps.templating import check_template, fill, template_columns

log = structlog.stdlib.get_logger()


class GenerativeConfig(StepConfig, ABC):
    """Settings every generative step has."""

    # Slow, and the last table whose generated texts are as the model gave them.
    keep_output: bool = Field(default=True, description=KEEP_OUTPUT_DESCRIPTION)
    text_column: str = "text"
    system_prompt: str | None = Field(
        default=None,
        description="replaces the step's own system prompt, and the settings that "
        "one is built from then do nothing; `{column}` is the row's value of that "
        "column, `{{` and `}}` are braces",
    )
    user_prompt: str | None = Field(
        default=None,
        description="what the model is asked about a row, in place of the step's "
        "own; it names at least one column as `{column}`, such as `Translate: "
        "{text}`; null: the step's own, which names text_column",
    )
    batch_size: PositiveInt = Field(
        default=2000,
        description="requests answered between two saves; a run that dies loses at "
        "most one batch",
    )
    max_failed_share: float = Field(
        default=0.05,
        ge=0,
        le=1,
        description="the step stops the run when a larger share of its distinct "
        "requests stays without an answer; requests an earlier run answered count "
        "as answered, and an answer that repeats a passage of its request does not "
        "count as one",
    )

    @field_validator("system_prompt")
    @classmethod
    def _system_prompt_can_be_filled(cls, template: str | None) -> str | None:
        if template is None:
            return None
        return check_template(template, needs_column=False)

    @field_validator("user_prompt")
    @classmethod
    def _user_prompt_names_a_column(cls, template: str | None) -> str | None:
        if template is None:
            return None
        return check_template(template, needs_column=True)


def read_answer(
    answer: Mapping[str, Any] | None, key: str, *, prompt: Prompt | None = None
) -> str | None:
    """Return the text the model gave under `key`; None unless it is an answer.

    An answer has words and is not a passage of the request: a model that hands a
    text back as it got it has not translated or summarized it.

    Args:
        answer: the tool arguments the model gave; None: the request failed.
        key: argument that holds the answer.
        prompt: the request, to tell an echo of it; None: not checked.
    """
    value = answer.get(key) if answer else None
    if not (isinstance(value, str) and value.strip()):
        return None
    if prompt is not None and value.strip() in prompt.user:
        return None
    return value


def build_prompts(
    table: pd.DataFrame, rows: Sequence[bool], *, system_prompt: str, user_prompt: str
) -> list[Prompt | None]:
    """Return the request of each row of `rows`, None for the others.

    Args:
        table: has every column the two templates name.
        rows: one true or false per row of `table`: whether the model is asked.
        system_prompt: template of what the model is told.
        user_prompt: template of what the model is asked.
    """
    names = template_columns(system_prompt + user_prompt)
    columns = {name: table[name].tolist() for name in names}
    prompts: list[Prompt | None] = []
    for index, asked in enumerate(rows):
        if not asked:
            prompts.append(None)
            continue
        values = {name: of_column[index] for name, of_column in columns.items()}
        prompts.append(Prompt(fill(system_prompt, values), fill(user_prompt, values)))
    return prompts


@define
class GenerativeStep[C: GenerativeConfig](Step[C], ABC):
    """Step that asks a chat model about rows and keeps what it answered."""

    extra: ClassVar[str | None] = "llm"
    requires: ClassVar[tuple[str, ...]] = ("litellm",)
    uses_llm: ClassVar[bool] = True

    def generate(
        self,
        table: pd.DataFrame,
        context: StepContext,
        *,
        rows: Sequence[bool],
        system_prompt: str,
        user_prompt: str,
        tool: Mapping[str, Any],
        answer_key: str,
    ) -> list[str | None]:
        """Return the model's answer for each row; None where it gave none.

        The step's own prompts are replaced by the ones of its config, if set.
        Each distinct request is sent once. Answers are saved in the step's folder
        after every batch, and a request an earlier run saved is not sent again.

        Args:
            table: has every column the two templates name.
            context: its folder is where the batches are saved and read back.
            rows: one true or false per row of `table`: whether the model is asked.
            system_prompt: the step's own template of what the model is told.
            user_prompt: the step's own template of what the model is asked.
            tool: function the model must call, in the OpenAI format.
            answer_key: argument of `tool` that holds the answer.

        Raises:
            ConfigError: no LLM is configured.
            DataError: more than `max_failed_share` of the requests got no answer.
        """
        if context.llm is None:
            raise ConfigError(
                f"step {self.name} calls an LLM and none is configured; set "
                "LLM_MODEL_NAME in .env"
            )
        if self.config.system_prompt is not None:
            system_prompt = self.config.system_prompt
        if self.config.user_prompt is not None:
            user_prompt = self.config.user_prompt
        self.check_columns(table, template_columns(system_prompt + user_prompt))
        prompts = build_prompts(
            table, rows, system_prompt=system_prompt, user_prompt=user_prompt
        )
        distinct = list(dict.fromkeys(prompt for prompt in prompts if prompt))

        answers, n_parts = _read_parts(context.work_dir)
        pending = [prompt for prompt in distinct if prompt not in answers]
        log.info(
            "requests_generating", n_saved=len(distinct) - len(pending), n=len(pending)
        )
        # One bar for all requests, shown on a terminal only and removed when done.
        bar = tqdm(total=len(pending), desc=self.name, disable=None, leave=False)
        for batch in batched(pending, self.config.batch_size, strict=False):
            replies = context.llm.call_tool(batch, tool=tool, on_answer=bar.update)
            done = {
                prompt: answer
                for prompt, reply in zip(batch, replies, strict=True)
                if (answer := read_answer(reply, answer_key, prompt=prompt)) is not None
            }
            if done:
                part = pd.DataFrame(
                    {
                        "system": [prompt.system for prompt in done],
                        "user": [prompt.user for prompt in done],
                        "answer": list(done.values()),
                    }
                )
                tables.write(part, context.work_dir / f"part-{n_parts:05d}.parquet")
                n_parts += 1
                answers |= done
            log.info("batch_generated", n=len(batch), n_failed=len(batch) - len(done))
        bar.close()

        n_failed = sum(prompt not in answers for prompt in distinct)
        if distinct and n_failed / len(distinct) > self.config.max_failed_share:
            raise DataError(
                f"step {self.name}: {n_failed} of {len(distinct)} requests got no "
                f"answer, more than max_failed_share {self.config.max_failed_share}; "
                "the others are saved, so resume the run to ask for these again"
            )
        return [answers.get(prompt) if prompt else None for prompt in prompts]


def _read_parts(work_dir: Path) -> tuple[dict[Prompt, str], int]:
    """Return the answers an earlier run saved, and how many files hold them."""
    parts = sorted(work_dir.glob("part-*.parquet"))
    answers: dict[Prompt, str] = {}
    for part in parts:
        saved = pd.read_parquet(part)
        if not {"system", "user", "answer"} <= set(saved.columns):
            raise DataError(
                f"{part} was saved by an older version and cannot be read; delete "
                f"{work_dir} and resume: the step then asks the model again"
            )
        requests = zip(saved["system"], saved["user"], saved["answer"], strict=True)
        answers |= {Prompt(system, user): answer for system, user, answer in requests}
    return answers, len(parts)
