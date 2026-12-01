"""`summary_generative` summarizes each long text once and leaves short ones empty."""

import pandas as pd

from ingestkit.pipeline.steps.base import StepContext, StepFactory
from ingestkit.pipeline.steps.generative.summary import build_system_prompt

TABLE = pd.DataFrame({"text": ["a long text here", "short", "a long text here"]})


def _step(**settings):
    return StepFactory.from_config(
        {"kind": "summary_generative", "name": "summary", "min_chars": 10, **settings}
    )


def test_system_prompt_names_the_length_and_the_language():
    assert "at most 40 words" in build_system_prompt(40, None)
    assert "in the language of the text" in build_system_prompt(40, None)
    assert "in English." in build_system_prompt(40, "English")


def test_long_texts_get_a_summary_once_and_short_ones_an_empty_one(fake_llm, context):
    llm = fake_llm()

    result = _step().process(TABLE, StepContext(context.work_dir, llm=llm))

    assert result.table["summary"].tolist() == [
        "A LONG TEXT HERE",
        "",
        "A LONG TEXT HERE",
    ]
    assert result.table["text"].tolist() == TABLE["text"].tolist()
    assert llm.prompts == ["Summarize the following text.\n\nTEXT: a long text here"]
    assert result.facts == {"texts_to_summarize": 1, "texts_failed": 0}


def test_a_failed_summary_is_empty_when_the_share_is_allowed(fake_llm, context):
    llm = fake_llm(failing={"a long text here"})

    result = _step(max_failed_share=1).process(
        TABLE, StepContext(context.work_dir, llm=llm)
    )

    assert result.table["summary"].tolist() == ["", "", ""]
    assert result.facts["texts_failed"] == 1
