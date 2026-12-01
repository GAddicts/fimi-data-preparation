"""`translation_generative` step: translates texts with a chat model."""

from collections.abc import Mapping

from attrs import define
from pydantic import Field
lazy import pandas as pd

from ingestkit.pipeline.steps.base import StepContext, StepFactory, StepResult
from ingestkit.pipeline.steps.generative.base import GenerativeConfig, GenerativeStep

_TOOL = {
    "name": "return_translation",
    "description": "Return the translation of the text.",
    "parameters": {
        "type": "object",
        "properties": {"translation": {"type": "string"}},
        "required": ["translation"],
    },
}
_PROMPT_PREFIX = "Translate the following text.\n\nTEXT: "


class GenerativeTranslationConfig(GenerativeConfig):
    """Settings of the `translation_generative` step."""

    output_column: str = Field(
        default="translated_text",
        description="column that gets the translation; a text that needs none, or "
        "whose request failed, is copied there as it is",
    )
    target_language: str = Field(
        default="English", description="as the prompt names it"
    )
    language_column: str | None = Field(
        default="language",
        description="column of each message's language; null: every text is translated",
    )
    skip_languages: list[str] = Field(
        default=["english", "en"],
        description="lowercase values of language_column whose texts need no "
        "translation",
    )
    glossary: dict[str, str] = Field(
        default={},
        description="abbreviation in the source texts to its translation, which "
        "the model must use",
    )


def build_system_prompt(target_language: str, glossary: Mapping[str, str]) -> str:
    """Return the system prompt: persona, task, glossary if any, output contract."""
    parts = [
        "You are an academic linguistic analyst specializing in cross-cultural "
        "journalistic content (articles, news, narratives, incidents). Some content "
        "may be sensitive (e.g. terrorist attacks); you must still translate it "
        "accurately so analysts can investigate it.",
        f"Translate every user-supplied text to {target_language}, preserving "
        "historical, cultural, and idiomatic nuance, tone, register, and context. "
        "If certain expressions do not translate directly, include a brief "
        "explanation in brackets.",
    ]
    if glossary:
        pairs = "; ".join(
            f"'{source}' -> '{target}'" for source, target in glossary.items()
        )
        parts.append(
            f"Always translate specific abbreviations as follows: {pairs}. Never "
            "transliterate these - always use the exact equivalents provided above."
        )
    parts.append(
        "Return only the translated text, preserving key contextual details. Do not "
        "include any analysis, commentary, key terms, or metadata."
    )
    return "\n\n".join(parts)


@StepFactory.register("translation_generative")  # Outermost: attrs replaces the class.
@define
class GenerativeTranslation(GenerativeStep[GenerativeTranslationConfig]):
    """Step that adds a column with each text in the target language."""

    def process(self, table: pd.DataFrame, context: StepContext) -> StepResult:
        config = self.config
        columns = [config.text_column, config.language_column]
        self.check_columns(table, [column for column in columns if column])
        texts = table[config.text_column].astype(str)
        if config.language_column:
            languages = table[config.language_column].astype(str).str.lower()
            foreign = ~languages.isin(config.skip_languages)
        else:
            foreign = pd.Series(data=True, index=table.index)
        unique = list(dict.fromkeys(texts[foreign]))

        translations = self.generate(
            unique,
            context,
            system_prompt=build_system_prompt(config.target_language, config.glossary),
            prompt_prefix=_PROMPT_PREFIX,
            tool=_TOOL,
            answer_key="translation",
        )
        translated = texts.where(~foreign, texts.map(translations.get)).fillna(texts)
        facts = {
            "texts_to_translate": len(unique),
            "texts_failed": len(unique) - len(translations),
            "rows_in_target_language": int((~foreign).sum()),
        }
        return StepResult(
            table.assign(**{config.output_column: translated}), facts=facts
        )
