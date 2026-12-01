"""`summary_generative` step: adds a short summary of each long text."""

from attrs import define
from pydantic import Field, NonNegativeInt, PositiveInt
lazy import pandas as pd

from ingestkit.pipeline.steps.base import StepContext, StepFactory, StepResult
from ingestkit.pipeline.steps.generative.base import GenerativeConfig, GenerativeStep
from ingestkit.pipeline.steps.templating import literal

_TOOL = {
    "name": "return_summary",
    "description": "Return the summary of the text.",
    "parameters": {
        "type": "object",
        "properties": {"summary": {"type": "string"}},
        "required": ["summary"],
    },
}
_USER_PROMPT = "Summarize the following text.\n\nTEXT: {{{column}}}"


class GenerativeSummaryConfig(GenerativeConfig):
    """Settings of the `summary_generative` step."""

    output_column: str = Field(
        default="summary",
        description="column that gets the summary; empty for a text that is too "
        "short or whose request failed",
    )
    min_chars: NonNegativeInt = Field(
        default=1500, description="a shorter text gets no summary"
    )
    max_words: PositiveInt = Field(
        default=60,
        description="length the step's own system prompt asks for; the model may "
        "exceed it",
    )
    language: str | None = Field(
        default=None,
        description="language of the summary, as the step's own system prompt "
        "names it; null: the language of the text",
    )


def build_system_prompt(max_words: int, language: str | None) -> str:
    """Return the system prompt: what a summary must hold, its length and language."""
    return "\n\n".join(
        [
            "You summarize news articles and social media posts for analysts who "
            "study information campaigns. Some content may be sensitive; summarize "
            "it accurately all the same.",
            f"Write one summary of at most {max_words} words that says who did or "
            "claimed what, where and when, so that a single paragraph of the text "
            "read next to it can be understood without the rest.",
            f"Write the summary in {language or 'the language of the text'}.",
            "Return only the summary, without commentary and without opinions that "
            "the text does not state.",
        ]
    )


@StepFactory.register("summary_generative")  # Outermost: attrs replaces the class.
@define
class GenerativeSummary(GenerativeStep[GenerativeSummaryConfig]):
    """Step that adds a column with what each long text is about."""

    def process(self, table: pd.DataFrame, context: StepContext) -> StepResult:
        config = self.config
        self.check_columns(table, [config.text_column])
        texts = table[config.text_column].astype(str)
        is_long = texts.str.len() >= config.min_chars
        answers = self.generate(
            table,
            context,
            rows=is_long.tolist(),
            # The step's own instruction is text, not a template: its braces stay.
            system_prompt=literal(
                build_system_prompt(config.max_words, config.language)
            ),
            user_prompt=_USER_PROMPT.format(column=config.text_column),
            tool=_TOOL,
            answer_key="summary",
        )
        # Empty, not missing: a template step with "{summary}" then leaves the text.
        summaries = ["" if answer is None else answer for answer in answers]
        n_failed = sum(
            asked and answer is None
            for asked, answer in zip(is_long, answers, strict=True)
        )
        facts = {"rows_to_summarize": int(is_long.sum()), "rows_failed": n_failed}
        return StepResult(
            table.assign(**{config.output_column: summaries}), facts=facts
        )
