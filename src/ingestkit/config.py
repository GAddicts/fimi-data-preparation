"""Schemas of the entry configs; `make configs` mirrors them to configs/defaults/."""

from pathlib import Path
from typing import Literal

from pydantic import Field, NonNegativeInt

from nuikit.config import Schema
from nuikit.configgen import ConfigFile
from nuikit.logging import LogFormat, LogLevel

from ingestkit.llm import LLMConfig
from ingestkit.pipeline.builder import InputConfig, PipelineConfig
from ingestkit.pipeline.steps.base import StepFactory


class MainConfig(Schema):
    """Entry config of `ingestkit-run` (configs/run.yaml)."""

    run_name: str = Field(
        default="${now:%Y-%m-%d_%H-%M-%S}", description="directory under runs/"
    )
    seed: NonNegativeInt = 42
    deterministic: bool = Field(
        default=False, description="true: deterministic torch kernels, slower"
    )
    log_level: LogLevel = Field(default="info", description="debug|info|warning|error")
    log_format: LogFormat = Field(
        default="auto",
        description="auto|console|json; auto: console in a terminal, JSON otherwise",
    )
    device: Literal["cpu", "cuda", "mps"] = Field(
        default="cpu",
        description="cpu|cuda|mps; recipes pass it to the chunking step",
    )
    resume_from: Path | None = Field(
        default=None,
        description="directory of a run to continue: its finished steps are "
        "skipped and the rest write there; null: a new run",
    )
    input: InputConfig
    llm: LLMConfig = LLMConfig()
    pipeline: PipelineConfig


GENERATED = (
    ConfigFile("defaults/run.yaml", MainConfig, groups=("pipeline",)),
    *StepFactory.config_files(),
)
