"""The builder refuses, before a run starts, what would stop it later."""

import pandas as pd
import pytest
from pydantic import ValidationError

from nuikit.errors import ConfigError

import ingestkit.pipeline.steps  # noqa: F401  Registers the kinds.
from ingestkit.pipeline import tables
from ingestkit.pipeline.builder import InputConfig, PipelineConfig, build

STEPS = {
    "ws": {"kind": "whitespace_normalizing", "name": "ws"},
    "tr": {"kind": "translation_generative", "name": "tr", "language_column": None},
    "off": {"kind": "whitespace_normalizing", "name": "off", "enabled": False},
}


def _config(*order, steps=STEPS):
    return PipelineConfig(steps=steps, execution_order=list(order))


@pytest.fixture
def raw(tmp_path) -> InputConfig:
    tables.write(pd.DataFrame({"text": ["a  b"]}), tmp_path / "raw.parquet")
    return InputConfig(path=tmp_path / "raw.parquet")


def test_steps_left_out_of_the_order_are_not_validated_and_disabled_ones_not_built(raw):
    config = _config("ws", "off", steps={**STEPS, "broken": {"no": "kind"}})

    pipeline = build(config, raw)

    assert [step.name for step in pipeline.steps] == ["ws"]


@pytest.mark.parametrize(
    ("order", "steps", "message"),
    [
        (["ws", "nope"], STEPS, "names nope"),
        (["ws", "ws"], STEPS, "more than once"),
        (["ws", "x"], {**STEPS, "x": {"name": "x"}}, "has no `kind`"),
        (["ws", "x"], {**STEPS, "x": STEPS["ws"]}, "share the name ws"),
    ],
)
def test_an_order_the_steps_do_not_fit_is_refused(order, steps, message):
    with pytest.raises(ValidationError, match=message):
        PipelineConfig(steps=steps, execution_order=order)


def test_a_missing_input_is_refused(tmp_path):
    with pytest.raises(ConfigError, match="does not exist"):
        build(_config("ws"), InputConfig(path=tmp_path / "none.parquet"))


def test_a_step_that_calls_an_llm_needs_one_and_checks_that_it_answers(raw, fake_llm):
    llm = fake_llm()

    with pytest.raises(ConfigError, match="step tr calls an LLM"):
        build(_config("ws", "tr"), raw)
    pipeline = build(_config("ws", "tr"), raw, llm=llm)

    assert _config("ws", "tr").uses_llm
    assert not _config("ws").uses_llm
    assert llm.checks == 1
    assert pipeline.llm is llm


def test_a_missing_package_names_the_extra_to_install(raw, monkeypatch):
    from ingestkit.pipeline.steps.generative.translation import (
        GenerativeTranslation,
    )

    monkeypatch.setattr(GenerativeTranslation, "requires", ("not_installed_pkg",))

    with pytest.raises(ConfigError, match=r"not_installed_pkg.*uv sync --extra llm"):
        build(_config("tr"), raw)


def test_resuming_needs_a_checkpoint_that_fits_and_no_llm_for_finished_steps(
    raw, tmp_path, fake_llm
):
    work_dir = tmp_path / "run"
    with pytest.raises(ConfigError, match=r"has no checkpoint\.json"):
        build(_config("ws"), raw, resume_from=work_dir)
    build(_config("tr"), raw, llm=fake_llm()).execute(work_dir)
    raw.path.unlink()

    resumed = build(_config("tr", "ws"), raw, resume_from=work_dir)
    with pytest.raises(ConfigError, match="other settings"):
        build(_config("ws", "tr"), raw, resume_from=work_dir)

    assert resumed.llm is None
