"""Fixtures and fakes shared by the tests: a scripted LLM and a step context."""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest
import rootutils
from attrs import define, field

from ingestkit.llm import Prompt
from ingestkit.pipeline.steps.base import Step, StepConfig, StepContext, StepResult

# Sets PROJECT_ROOT, which configs/run.yaml reads, for tests that compose configs.
rootutils.setup_root(__file__, indicator=".project-root")


@define
class FakeLLM:
    """LLM client that answers with the text in upper case, except for `failing`."""

    failing: set[str] = field(factory=set)
    prompts: list[str] = field(factory=list)
    system_prompts: list[str] = field(factory=list)
    checks: int = 0

    def check(self) -> None:
        self.checks += 1

    def call_tool(
        self,
        prompts: Sequence[Prompt],
        *,
        tool: Mapping[str, Any],
        on_answer: Callable[[], object] | None = None,
    ) -> list[dict[str, Any] | None]:
        for _ in prompts:
            if on_answer is not None:
                on_answer()
        self.prompts += [prompt.user for prompt in prompts]
        self.system_prompts += [prompt.system for prompt in prompts]
        texts = [prompt.user.rpartition("TEXT: ")[2] for prompt in prompts]
        answer_key = tool["parameters"]["required"][0]
        return [
            None if text in self.failing else {answer_key: text.upper()}
            for text in texts
        ]


@define
class TopicModel:
    """Encoder that counts each topic word of a text and returns a unit vector."""

    topics: tuple[str, ...] = ("apple", "car")

    def encode(self, texts: Sequence[str], **kwargs: Any) -> np.ndarray:
        counts = np.array(
            [[text.count(topic) for topic in self.topics] for text in texts], float
        )
        return counts / np.linalg.norm(counts, axis=1, keepdims=True)


class AddStepConfig(StepConfig):
    """Settings of AddStep: what it does instead of adding its column."""

    kind: str = "add"
    fail: bool = False
    drop_all: bool = False


@define
class AddStep(Step[AddStepConfig]):
    """Step that adds a column named after itself and records that it ran."""

    kind = "add"
    calls: ClassVar[list[str]] = []

    def process(self, table: pd.DataFrame, context: StepContext) -> StepResult:
        self.calls.append(self.name)
        if self.config.fail:
            raise RuntimeError("boom")
        if self.config.drop_all:
            return StepResult(table.iloc[:0])
        return StepResult(table.assign(**{self.name: 1}), facts={"added": self.name})


@pytest.fixture
def add_step() -> type[AddStep]:
    """Return the AddStep class with no recorded calls."""
    AddStep.calls.clear()
    return AddStep


@pytest.fixture
def topic_model() -> TopicModel:
    """Return an encoder that tells texts about apples from texts about cars."""
    return TopicModel()


@pytest.fixture
def fake_llm() -> type[FakeLLM]:
    """Return the FakeLLM class, to build a client that fails chosen texts."""
    return FakeLLM


@pytest.fixture
def context(tmp_path) -> StepContext:
    """Return a context whose step folder is in a temporary directory."""
    return StepContext(work_dir=tmp_path / "steps" / "step")


@pytest.fixture
def raw_messages() -> pd.DataFrame:
    """Return six raw messages with the column names of the articles project."""
    texts = [
        "Prices rose again in the capital this week, officials said.",
        "Prices rose again in the capital this week, officials said.",
        "The harvest was good   this year,\n\n\nfarmers report \U0001f525 https://t.me/x",
        None,
        "Too short",
        "Election observers arrived in the northern districts on Monday.",
    ]
    urls = [
        "https://t.me/news_md/101",
        "https://t.me/news_md/101",
        "https://www.t.me/agro/7",
        "https://t.me/agro/8",
        "https://t.me/agro/9",
        "https://elsewhere.md/t.me/fake",
    ]
    return pd.DataFrame(
        {
            "doc_id": range(1, 7),
            "text": texts,
            "title": ["Prices", "Prices", "Harvest", "Empty", "Short", "Observers"],
            "url": urls,
            "source_domain": ["t.me"] * 6,
            "published_at": pd.Timestamp("2026-01-05", tz="UTC"),
            "language": ["english"] * 6,
            "likes": [3.0, 3.0, None, 1.0, 1.0, 2.0],
        }
    )


@pytest.fixture
def raw_path(tmp_path, raw_messages) -> Path:
    """Return the path of a parquet file holding `raw_messages`."""
    path = tmp_path / "raw_data.parquet"
    raw_messages.to_parquet(path, index=False)
    return path
