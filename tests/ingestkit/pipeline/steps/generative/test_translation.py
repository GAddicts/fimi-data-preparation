"""`translation_generative` translates each foreign text once and survives a restart."""

import pandas as pd

from ingestkit.pipeline.steps.base import StepContext, StepFactory
from ingestkit.pipeline.steps.generative.translation import build_system_prompt

TABLE = pd.DataFrame(
    {
        "text": ["privet", "salut", "privet", "hello"],
        "language": ["russian", "romanian", "russian", "English"],
    }
)


def _step(**settings):
    return StepFactory.from_config(
        {"kind": "translation_generative", "name": "translation", **settings}
    )


def test_system_prompt_names_the_language_and_lists_the_glossary():
    prompt = build_system_prompt("English", {"RM": "Moldova"})

    assert "to English" in prompt
    assert "'RM' -> 'Moldova'" in prompt
    assert "abbreviations" not in build_system_prompt("English", {})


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


def test_without_a_language_column_every_text_is_translated(fake_llm, context):
    llm = fake_llm()

    result = _step(language_column=None).process(
        TABLE.drop(columns="language"), StepContext(context.work_dir, llm=llm)
    )

    assert result.table["translated_text"].tolist()[3] == "HELLO"
