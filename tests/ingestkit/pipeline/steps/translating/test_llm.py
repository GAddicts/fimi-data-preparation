"""`llm_translating` translates each foreign text once and survives a restart."""

import pandas as pd
import pytest

from nuikit.errors import ConfigError, DataError

from ingestkit.pipeline.steps.base import StepContext, StepFactory
from ingestkit.pipeline.steps.translating.llm import (
    build_system_prompt,
    read_translation,
)

TABLE = pd.DataFrame(
    {
        "text": ["privet", "salut", "privet", "hello"],
        "language": ["russian", "romanian", "russian", "English"],
    }
)


def _step(**settings):
    return StepFactory.from_config(
        {"kind": "llm_translating", "name": "translation", **settings}
    )


def test_system_prompt_names_the_language_and_lists_the_glossary():
    prompt = build_system_prompt("English", {"RM": "Moldova"})

    assert "to English" in prompt
    assert "'RM' -> 'Moldova'" in prompt
    assert "abbreviations" not in build_system_prompt("English", {})


@pytest.mark.parametrize(
    "answer", [None, {}, {"translation": "  "}, {"translation": 3}]
)
def test_read_translation_refuses_an_answer_without_words(answer):
    assert read_translation(answer) is None


def test_foreign_texts_are_translated_once_and_the_target_language_is_copied(
    fake_llm, context
):
    llm = fake_llm()

    result = _step().process(TABLE, StepContext(context.work_dir, llm=llm))

    assert result.table["translated_text"].tolist() == [
        "PRIVET",
        "SALUT",
        "PRIVET",
        "hello",
    ]
    assert result.table["text"].tolist() == TABLE["text"].tolist()
    assert len(llm.prompts) == 2
    assert result.facts == {
        "texts_to_translate": 2,
        "texts_failed": 0,
        "rows_in_target_language": 1,
    }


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

    with pytest.raises(DataError, match="1 of 2 texts were not translated"):
        _step(max_failed_share=0.1).process(
            TABLE, StepContext(context.work_dir, llm=llm)
        )

    saved = pd.concat(map(pd.read_parquet, context.work_dir.glob("part-*.parquet")))
    assert saved["text"].tolist() == ["privet"]


def test_without_a_language_column_every_text_is_translated(fake_llm, context):
    llm = fake_llm()

    result = _step(language_column=None).process(
        TABLE.drop(columns="language"), StepContext(context.work_dir, llm=llm)
    )

    assert result.table["translated_text"].tolist()[3] == "HELLO"


def test_a_step_without_an_llm_is_a_config_error(context):
    with pytest.raises(ConfigError, match="calls an LLM"):
        _step().process(TABLE, context)
