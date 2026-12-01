"""Pipeline builder: turns the validated config into steps that are ready to run."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Self

from pydantic import BeforeValidator, Field, SerializeAsAny, model_validator

from nuikit.config import Schema
from nuikit.errors import ConfigError
from nuikit.registry import KindConfig

from ingestkit.llm import LLMClient
from ingestkit.pipeline import checkpoint, tables
from ingestkit.pipeline.runner import Pipeline
from ingestkit.pipeline.steps.base import Step, StepConfig, StepFactory

type _Step = Annotated[
    SerializeAsAny[StepConfig], BeforeValidator(StepFactory.validate)
]


class InputConfig(Schema):
    """Where the raw messages are."""

    path: Path = Field(
        description="parquet file, folder of parquet files, or CSV file; "
        "not read when the run resumes"
    )
    keep_copy: bool = Field(
        default=True,
        description="true: the run directory gets the raw messages as "
        "snapshots/00_input.parquet",
    )


class PipelineConfig(Schema):
    """Steps of a run and the order they run in."""

    steps: dict[str, _Step] = Field(
        default={},
        description="step configs by a key of your choice; `kind` picks the step",
    )
    execution_order: list[str] = Field(
        description="keys of steps, not their names, each once; a step left out "
        "does not run and is not validated",
    )

    @model_validator(mode="before")
    @classmethod
    def _steps_that_run(cls, data: Any) -> Any:
        """Drop the steps `execution_order` leaves out, before they are validated."""
        if not isinstance(data, Mapping):
            return data
        steps, order = data.get("steps", {}), data.get("execution_order")
        if (
            not isinstance(steps, Mapping)
            or not isinstance(order, Sequence)
            or isinstance(order, str)
        ):
            return data
        unknown = [key for key in order if key not in steps]
        if unknown:
            raise ValueError(
                f"execution_order names {', '.join(map(str, unknown))}, which "
                f"pipeline.steps does not define; its keys are "
                f"{', '.join(map(str, steps)) or 'none'}"
            )
        repeated = sorted({str(key) for key in order if order.count(key) > 1})
        if repeated:
            raise ValueError(
                f"execution_order names {', '.join(repeated)} more than once; "
                "to run a step twice, define it twice under different keys and names"
            )
        for key in order:
            step = steps[key]
            has_kind = isinstance(step, KindConfig) or (
                isinstance(step, Mapping) and step.get("kind")
            )
            if not has_kind:
                raise ValueError(
                    f"pipeline.steps.{key} has no `kind`: only an override defines "
                    f"it, not the recipe or the chunking group; define the step, or "
                    f"take {key} out of execution_order"
                )
        return {**data, "steps": {key: steps[key] for key in order}}

    @model_validator(mode="after")
    def _names_differ(self) -> Self:
        keys_by_name: dict[str, list[str]] = {}
        for key, step in self.steps.items():
            keys_by_name.setdefault(step.name, []).append(key)
        shared = {name: keys for name, keys in keys_by_name.items() if len(keys) > 1}
        if shared:
            name, keys = next(iter(shared.items()))
            raise ValueError(
                f"steps {' and '.join(keys)} share the name {name}: a name is a "
                "step's entry in the checkpoint and its folder; rename one of them"
            )
        return self

    @property
    def enabled_steps(self) -> list[StepConfig]:
        """Configs of the steps that run, in order."""
        return [step for step in self.steps.values() if step.enabled]

    @property
    def uses_llm(self) -> bool:
        """Whether a step that runs calls the LLM."""
        return any(
            StepFactory.get_class(step.kind).uses_llm for step in self.enabled_steps
        )


def build(
    config: PipelineConfig,
    input_config: InputConfig,
    *,
    llm: LLMClient | None = None,
    resume_from: Path | None = None,
) -> Pipeline:
    """Build the steps that run and refuse what would stop the run later.

    Args:
        config: what the run does; its disabled steps are left out.
        input_config: checked for a readable table unless the run resumes.
        llm: client for the steps that call a chat model; None: not configured.
        resume_from: run directory whose checkpoint the run continues; None: a
            new run, which reads the input.

    Raises:
        ConfigError: a package or the LLM a step needs is missing, the input is
            not there, or the checkpoint does not fit the configured steps.
    """
    steps = [StepFactory.from_config(step) for step in config.enabled_steps]
    _check_packages(steps)

    if resume_from is None:
        tables.check_readable(input_config.path)
        n_finished = 0
    else:
        n_finished = _count_finished(resume_from, steps)

    # A finished step is not run again, so it needs no LLM.
    if any(step.uses_llm for step in steps[n_finished:]):
        if llm is None:
            names = ", ".join(s.name for s in steps[n_finished:] if s.uses_llm)
            raise ConfigError(
                f"step {names} calls an LLM and none is configured; set "
                "LLM_MODEL_NAME and LLM_API_KEY in .env, or disable the step"
            )
        llm.check()
    return Pipeline(
        steps=steps,
        input_path=input_config.path,
        keep_input=input_config.keep_copy,
        llm=llm,
    )


def _check_packages(steps: Sequence[Step[Any]]) -> None:
    missing = {
        step.extra or step.name: step.missing_modules()
        for step in steps
        if step.missing_modules()
    }
    if missing:
        modules = sorted({m for found in missing.values() for m in found})
        extras = " ".join(f"--extra {extra}" for extra in sorted(missing))
        raise ConfigError(
            f"the pipeline needs {', '.join(modules)}, which is not installed; "
            f"run `uv sync {extras}`"
        )


def _count_finished(resume_from: Path, steps: Sequence[Step[Any]]) -> int:
    saved = checkpoint.read(resume_from)
    if saved is None:
        raise ConfigError(
            f"{resume_from} has no {checkpoint.FILE_NAME}; set resume_from to the "
            "directory of a run that finished at least one step, or to null"
        )
    if not (resume_from / saved.table).exists():
        raise ConfigError(
            f"the checkpoint of {resume_from} names {saved.table}, which is not "
            "there; start a new run"
        )
    configs = [step.config_json for step in steps]
    return checkpoint.count_finished(saved, configs)
