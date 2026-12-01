"""`llm_translating` step: translates texts with a chat model, saving as it goes."""

from collections.abc import Mapping
from itertools import batched
from pathlib import Path
from typing import Any, ClassVar

import structlog
from attrs import define
from pydantic import Field, PositiveInt
lazy import pandas as pd

from nuikit.errors import ConfigError, DataError

from ingestkit.pipeline import tables
from ingestkit.pipeline.steps.base import (
    KEEP_OUTPUT_DESCRIPTION,
    Step,
    StepConfig,
    StepContext,
    StepFactory,
    StepResult,
)

log = structlog.stdlib.get_logger()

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


class LLMTranslatingConfig(StepConfig):
    """Settings of the `llm_translating` step."""

    # Slow, and the last table whose translations are as the model gave them.
    keep_output: bool = Field(default=True, description=KEEP_OUTPUT_DESCRIPTION)
    text_column: str = "text"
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
        default=["english"],
        description="lowercase values of language_column whose texts need no "
        "translation",
    )
    glossary: dict[str, str] = Field(
        default={},
        description="abbreviation in the source texts to its translation, which "
        "the model must use",
    )
    batch_size: PositiveInt = Field(
        default=2000,
        description="texts translated between two saves; a run that dies loses "
        "at most one batch",
    )
    max_failed_share: float = Field(
        default=0.05,
        ge=0,
        le=1,
        description="the step stops the run when a larger share of the distinct "
        "texts it had to translate stays untranslated",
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


def read_translation(answer: Mapping[str, Any] | None) -> str | None:
    """Return the translation the model gave; None unless it is text with words."""
    translation = answer.get("translation") if answer else None
    if isinstance(translation, str) and translation.strip():
        return translation
    return None


@StepFactory.register("llm_translating")  # Outermost: attrs replaces the class.
@define
class LLMTranslating(Step[LLMTranslatingConfig]):
    """Step that adds a column with each text in the target language."""

    extra: ClassVar[str | None] = "llm"
    requires: ClassVar[tuple[str, ...]] = ("openai", "httpx2")
    uses_llm: ClassVar[bool] = True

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

        translations = self._translate(unique, context)
        n_failed = len(unique) - len(translations)
        if unique and n_failed / len(unique) > config.max_failed_share:
            raise DataError(
                f"step {self.name}: {n_failed} of {len(unique)} texts were not "
                f"translated, more than max_failed_share {config.max_failed_share}; "
                "the others are saved, so resume the run to ask for these again"
            )
        translated = texts.where(~foreign, texts.map(translations.get)).fillna(texts)
        facts = {
            "texts_to_translate": len(unique),
            "texts_failed": n_failed,
            "rows_in_target_language": int((~foreign).sum()),
        }
        return StepResult(
            table.assign(**{config.output_column: translated}), facts=facts
        )

    def _translate(self, texts: list[str], context: StepContext) -> dict[str, str]:
        """Return the translation of each text that has one, saved ones included."""
        if context.llm is None:
            raise ConfigError(
                f"step {self.name} calls an LLM and none is configured; set "
                "LLM_MODEL_NAME and LLM_API_KEY in .env"
            )
        translations, n_parts = _read_parts(context.work_dir)
        pending = [text for text in texts if text not in translations]
        log.info("texts_translating", n_saved=len(texts) - len(pending), n=len(pending))
        system_prompt = build_system_prompt(
            self.config.target_language, self.config.glossary
        )
        for batch in batched(pending, self.config.batch_size, strict=False):
            answers = context.llm.call_tool(
                [_PROMPT_PREFIX + text for text in batch],
                system_prompt=system_prompt,
                tool=_TOOL,
            )
            done = {
                text: translation
                for text, answer in zip(batch, answers, strict=True)
                if (translation := read_translation(answer)) is not None
            }
            if done:
                part = pd.DataFrame(
                    {"text": list(done), "translation": list(done.values())}
                )
                tables.write(part, context.work_dir / f"part-{n_parts:05d}.parquet")
                n_parts += 1
                translations |= done
            log.info("batch_translated", n=len(batch), n_failed=len(batch) - len(done))
        return {text: translations[text] for text in texts if text in translations}


def _read_parts(work_dir: Path) -> tuple[dict[str, str], int]:
    """Return the translations an earlier run saved, and how many files hold them."""
    parts = sorted(work_dir.glob("part-*.parquet"))
    translations: dict[str, str] = {}
    for part in parts:
        saved = pd.read_parquet(part)
        translations |= dict(zip(saved["text"], saved["translation"], strict=True))
    return translations, len(parts)
