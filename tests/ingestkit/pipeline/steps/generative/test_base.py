"""A generative step asks once per text, saves as it goes and counts what failed."""

import pandas as pd
import pytest

from nuikit.errors import ConfigError, DataError

from ingestkit.pipeline.steps.base import StepContext, StepFactory
from ingestkit.pipeline.steps.generative.base import read_answer

TABLE = pd.DataFrame(
    {
        "text": ["privet", "salut", "privet", "hello"],
        "language": ["russian", "romanian", "russian", "English"],
    }
)


def _step(**settings):
    """Return a translation step: the kind these tests drive `generate` through."""
    return StepFactory.from_config(
        {"kind": "translation_generative", "name": "translation", **settings}
    )


@pytest.mark.parametrize("answer", [None, {}, {"summary": "  "}, {"summary": 3}])
def test_read_answer_is_none_for_an_answer_without_words(answer):
    assert read_answer(answer, "summary") is None


def test_read_answer_returns_the_text_under_the_key():
    assert read_answer({"summary": "words", "other": "x"}, "summary") == "words"


def test_a_second_run_asks_only_for_the_texts_the_first_did_not_save(fake_llm, context):
    failing = fake_llm(failing={"salut"})
    step = _step(max_failed_share=1, batch_size=1)
    first = step.process(TABLE, StepContext(context.work_dir, llm=failing))
    working = fake_llm()

    second = step.process(TABLE, StepContext(context.work_dir, llm=working))

    assert first.table["translated_text"].tolist()[1] == "salut"
    assert first.facts["texts_failed"] == 1
    assert working.prompts == ["Translate the following text.\n\nTEXT: salut"]
    assert second.table["translated_text"].tolist()[1] == "SALUT"


def test_too_many_failures_stop_the_run_after_saving_the_rest(fake_llm, context):
    llm = fake_llm(failing={"salut"})

    with pytest.raises(DataError, match="1 of 2 texts got no answer"):
        _step(max_failed_share=0.1).process(
            TABLE, StepContext(context.work_dir, llm=llm)
        )

    saved = pd.concat(map(pd.read_parquet, context.work_dir.glob("part-*.parquet")))
    assert saved["text"].tolist() == ["privet"]


def test_a_step_without_an_llm_is_a_config_error(context):
    with pytest.raises(ConfigError, match="calls an LLM"):
        _step().process(TABLE, context)
