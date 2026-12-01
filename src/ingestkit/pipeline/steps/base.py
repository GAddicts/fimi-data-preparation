"""Step base: one table-in, table-out step of the pipeline, and its registry."""

import importlib.util
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar, cast

from attrs import define, field, frozen
from pydantic import Field
lazy import pandas as pd
lazy from tqdm import tqdm

from nuikit.configgen import ConfigFile
from nuikit.errors import DataError
from nuikit.registry import Configurable, ConfigurableFactory, KindConfig

from ingestkit.llm import LLMClient

CONFIG_GROUP = "steps"
# Shared with the step configs that change the default of `keep_output`.
KEEP_OUTPUT_DESCRIPTION = (
    "true: the table after this step stays in the run directory, under snapshots/, "
    "unless the step is the last, whose table is messages.parquet; false: the next "
    "checkpoint replaces it"
)


@frozen
class StepContext:
    """What the pipeline hands a step besides the table."""

    # The step's own folder in the run directory; the step creates it when it writes.
    work_dir: Path
    llm: LLMClient | None = field(default=None, kw_only=True)


@frozen
class StepResult:
    """Table a step hands on, and what it reports about its work."""

    table: pd.DataFrame
    # Written to metadata/etl.json under the step's name; JSON values only.
    facts: Mapping[str, Any] = field(factory=dict, kw_only=True)


class StepConfig(KindConfig, ABC):
    """Settings every step has."""

    name: str = Field(
        pattern=r"^[A-Za-z0-9_-]+$",
        description="letters, digits, _ and -; names the step in the checkpoint, "
        "in metadata/etl.json and, for a step that writes files, its folder",
    )
    enabled: bool = True
    keep_output: bool = Field(default=False, description=KEEP_OUTPUT_DESCRIPTION)


@define
class Step[C: StepConfig](Configurable[C], ABC):
    """One step of the pipeline: takes the messages table, returns the next one."""

    # Extra of pyproject.toml that provides `requires`; None: the base install does.
    extra: ClassVar[str | None] = None
    # Modules the step imports when it runs.
    requires: ClassVar[tuple[str, ...]] = ()
    uses_llm: ClassVar[bool] = False

    def missing_modules(self) -> list[str]:
        """Return the modules of `requires` that are not installed."""
        return [m for m in self.requires if importlib.util.find_spec(m) is None]

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def config_json(self) -> dict[str, Any]:
        """The settings as JSON values, as a checkpoint records them."""
        return self.config.model_dump(mode="json")

    @abstractmethod
    def process(self, table: pd.DataFrame, context: StepContext) -> StepResult:
        """Return the table after this step; `table` itself is left as it is."""

    def check_columns(self, table: pd.DataFrame, columns: Iterable[str]) -> None:
        """Raise DataError when `table` lacks one of `columns`."""
        missing = [column for column in columns if column not in table]
        if missing:
            raise DataError(
                f"step {self.name}: the table has no column {', '.join(missing)}; "
                f"it has {', '.join(map(str, table.columns))}; rename the columns "
                "in a columns_normalizing step, or point the step at another column"
            )


def column(table: pd.DataFrame, name: str) -> pd.Series:
    """Return one column; pandas types `table[name]` as a column or a table."""
    return cast("pd.Series", table[name])


def rows(table: pd.DataFrame, mask: pd.Series | Sequence[bool]) -> pd.DataFrame:
    """Return the rows where `mask`, one true or false per row, is true."""
    return cast("pd.DataFrame", table.loc[mask])


def progress[T](
    items: Iterable[T], *, desc: str, total: int | None = None
) -> Iterator[T]:
    """Yield `items` under a progress bar, which shows on a terminal only.

    The bar is removed when the items are through, so a run's log stays whole.

    Args:
        items: what a slow loop goes over.
        desc: label of the bar, such as the step's name.
        total: number of items, when `items` cannot tell.
    """
    yield from tqdm(items, desc=desc, total=total, disable=None, leave=False)


class StepFactory(ConfigurableFactory[Step[Any]]):
    """Registry of step kinds; a step's `kind` under pipeline.steps selects one.

    It sets no `config_group`: nuikit would write every mirror into one folder, and
    `config_files` writes them by category instead.
    """

    @classmethod
    def config_files(cls) -> list[ConfigFile]:
        """Return `steps/<category>/<module>.yaml` for each kind, as its module lies."""
        return [
            ConfigFile(cls.config_path(kind), cls.get_class(kind).Config, kind=kind)
            for kind in cls.list_registered()
        ]

    @classmethod
    def config_path(cls, kind: str) -> str:
        """Return the mirror of `kind`, relative to the configs directory."""
        category, module = cls.get_class(kind).__module__.split(".")[-2:]
        return f"{CONFIG_GROUP}/{category}/{module}.yaml"
