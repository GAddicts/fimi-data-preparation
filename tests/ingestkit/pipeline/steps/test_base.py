"""Every step kind has a mirror in its category folder and names missing columns."""

import pandas as pd
import pytest

from nuikit.errors import DataError

import ingestkit.pipeline.steps  # noqa: F401  Registers the kinds.
from ingestkit.pipeline.steps.base import StepFactory, progress


def test_config_path_follows_the_category_folder_of_the_step_module():
    assert (
        StepFactory.config_path("semantic_chunking") == "steps/chunking/semantic.yaml"
    )


def test_every_kind_is_named_after_its_category():
    for kind in StepFactory.list_registered():
        category = StepFactory.get_class(kind).__module__.split(".")[-2]

        assert kind.endswith(f"_{category}"), kind


def test_check_columns_names_the_missing_column_and_the_ones_the_table_has():
    step = StepFactory.from_config({"kind": "whitespace_normalizing", "name": "ws"})

    with pytest.raises(DataError, match=r"no column text; it has body"):
        step.check_columns(pd.DataFrame({"body": ["a"]}), ["text"])


def test_progress_yields_every_item_in_order_and_prints_nothing_off_a_terminal(capsys):
    items = list(progress(iter("abc"), desc="step", total=3))

    assert (items, capsys.readouterr().err) == (["a", "b", "c"], "")
