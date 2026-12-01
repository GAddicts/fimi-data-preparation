"""`noise_normalizing` step: removes URLs, emojis, tags and numbers from texts."""

import re

from attrs import define
from pydantic import Field
lazy import pandas as pd

from ingestkit.pipeline.steps.base import (
    Step,
    StepConfig,
    StepContext,
    StepFactory,
    StepResult,
    progress,
)

_URL = re.compile(r"(?:https?://|www\.)\S+")
# Pictographs, flags, dingbats, variation selectors and the joiner between them.
_EMOJI = re.compile(
    "[\U0001f000-\U0001faff\U00002600-\U000027bf\U00002b00-\U00002bff"
    "\U0000fe00-\U0000fe0f\U0000200d\U000020e3]+"
)
_HASHTAG = re.compile(r"(?<!\w)#\w+")
_MENTION = re.compile(r"(?<!\w)@\w+")
# VK's link to a user, `[id123|Name]`.
_USER_ID = re.compile(r"\[id\d+(?:\|[^\]]+)?\]")
_CARD_NUMBER = re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")
# International form only: without the plus, dates and large numbers would match.
_PHONE_NUMBER = re.compile(r"(?<!\w)\+\d[\d\s().-]{8,}\d(?!\w)")


class NoiseNormalizingConfig(StepConfig):
    """Settings of the `noise_normalizing` step."""

    text_column: str = "text"
    urls: bool = True
    emojis: bool = True
    hashtags: bool = Field(default=True, description="true: `#word` is removed whole")
    mentions: bool = Field(default=True, description="true: `@word` is removed whole")
    user_ids: bool = Field(default=True, description="true: `[id123|Name]` is removed")
    card_numbers: bool = Field(default=True, description="true: 16 digits are removed")
    phone_numbers: bool = Field(
        default=True,
        description="true: a number that starts with `+` and runs for 10 or more "
        "digits and separators is removed",
    )


def remove_noise(text: str, patterns: list[re.Pattern[str]]) -> str:
    """Return `text` without what `patterns` match, single-spaced."""
    for pattern in patterns:
        text = pattern.sub(" ", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


@StepFactory.register("noise_normalizing")  # Outermost: attrs replaces the class.
@define
class NoiseNormalizing(Step[NoiseNormalizingConfig]):
    """Step that leaves the words of a text and drops what is not prose."""

    def patterns(self) -> list[re.Pattern[str]]:
        """Return the patterns the config switches on; cards before phones."""
        config = self.config
        switched = [
            (config.urls, _URL),
            (config.user_ids, _USER_ID),
            (config.card_numbers, _CARD_NUMBER),
            (config.phone_numbers, _PHONE_NUMBER),
            (config.emojis, _EMOJI),
            (config.hashtags, _HASHTAG),
            (config.mentions, _MENTION),
        ]
        return [pattern for on, pattern in switched if on]

    def process(self, table: pd.DataFrame, context: StepContext) -> StepResult:
        column = self.config.text_column
        self.check_columns(table, [column])
        patterns = self.patterns()
        texts = [
            remove_noise(str(text), patterns)
            for text in progress(table[column], desc=self.name)
        ]
        return StepResult(table.assign(**{column: texts}))
