"""A generative step asks once per text, saves as it goes and counts what failed."""

import pandas as pd
import pytest
from pydantic import ValidationError

from nuikit.errors import ConfigError, DataError

from ingestkit.llm import Prompt
from ingestkit.pipeline.steps.base import StepContext, StepFactory
from ingestkit.pipeline.steps.generative.base import build_prompts, read_answer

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


def test_read_answer_refuses_an_echo_of_the_request():
    prompt = Prompt("s", "Translate.\n\nTEXT: privet mir")
    echo, translation = {"t": " privet mir "}, {"t": "hello world"}

    assert (
        read_answer(echo, "t", prompt=prompt),
        read_answer(translation, "t", prompt=prompt),
        read_answer(echo, "t"),
    ) == (None, "hello world", " privet mir ")


def test_read_answer_returns_the_text_under_the_key():
    assert read_answer({"summary": "words", "other": "x"}, "summary") == "words"


def test_a_second_run_asks_only_for_the_texts_the_first_did_not_save(fake_llm, context):
    failing = fake_llm(failing={"salut"})
    step = _step(max_failed_share=1, batch_size=1)
    first = step.process(TABLE, StepContext(context.work_dir, llm=failing))
    working = fake_llm()

    second = step.process(TABLE, StepContext(context.work_dir, llm=working))

    assert first.table["translated_text"].tolist()[1] == "salut"
    assert first.facts["rows_failed"] == 1
    assert working.prompts == ["Translate the following text.\n\nTEXT: salut"]
    assert failing.progress == ["translation 1/2", "translation 2/2"]
    assert second.table["translated_text"].tolist()[1] == "SALUT"


def test_too_many_failures_stop_the_run_after_saving_the_rest(fake_llm, context):
    llm = fake_llm(failing={"salut"})

    with pytest.raises(DataError, match="1 of 2 requests got no answer"):
        _step(max_failed_share=0.1).process(
            TABLE, StepContext(context.work_dir, llm=llm)
        )

    saved = pd.concat(map(pd.read_parquet, context.work_dir.glob("part-*.parquet")))
    assert saved["user"].tolist() == ["Translate the following text.\n\nTEXT: privet"]


def test_a_step_without_an_llm_is_a_config_error(context):
    with pytest.raises(ConfigError, match="calls an LLM"):
        _step().process(TABLE, context)


def test_prompts_of_the_config_replace_the_steps_own_and_take_values_of_columns(
    fake_llm, context
):
    llm = fake_llm()
    step = _step(
        system_prompt="Translate from {language}. Keep {{braces}}.",
        user_prompt="Title and TEXT: {text}",
    )

    result = step.process(TABLE, StepContext(context.work_dir, llm=llm))

    assert (llm.system_prompts, llm.prompts) == (
        [
            "Translate from russian. Keep {braces}.",
            "Translate from romanian. Keep {braces}.",
        ],
        ["Title and TEXT: privet", "Title and TEXT: salut"],
    )
    assert result.table["translated_text"].tolist()[:2] == ["PRIVET", "SALUT"]


def test_build_prompts_asks_only_about_the_chosen_rows():
    prompts = build_prompts(
        TABLE, [True, False, True, False], system_prompt="s", user_prompt="{text}!"
    )

    assert prompts == [Prompt("s", "privet!"), None, Prompt("s", "privet!"), None]


def test_a_prompt_that_names_a_column_the_table_lacks_is_a_data_error(
    fake_llm, context
):
    step = _step(user_prompt="{nothing} {text}")

    with pytest.raises(DataError, match="no column nothing"):
        step.process(TABLE, StepContext(context.work_dir, llm=fake_llm()))


@pytest.mark.parametrize(
    ("field", "template", "message"),
    [
        ("user_prompt", "no column named", "names no column"),
        ("user_prompt", "", "names no column"),
        ("system_prompt", "{text!r}", "not a plain column name"),
    ],
)
def test_a_prompt_that_cannot_be_filled_is_refused_with_the_config(
    field, template, message
):
    with pytest.raises(ValidationError, match=message):
        _step(**{field: template})


def test_answers_saved_in_an_older_format_are_refused_with_what_to_delete(
    fake_llm, context
):
    context.work_dir.mkdir(parents=True)
    old = pd.DataFrame({"text": ["privet"], "answer": ["PRIVET"]})
    old.to_parquet(context.work_dir / "part-00000.parquet")

    with pytest.raises(DataError, match="saved by an older version"):
        _step().process(TABLE, StepContext(context.work_dir, llm=fake_llm()))
