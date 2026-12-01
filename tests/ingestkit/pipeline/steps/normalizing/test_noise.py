"""`noise_normalizing` removes what its switches name and nothing else."""

import re

import pandas as pd
import pytest

from ingestkit.pipeline.steps.base import StepFactory
from ingestkit.pipeline.steps.normalizing.noise import remove_noise


def test_remove_noise_puts_one_space_where_a_match_was():
    assert remove_noise("a  XX b XX", [re.compile("XX")]) == "a b"


def _clean(text, context, **settings):
    step = StepFactory.from_config(
        {"kind": "noise_normalizing", "name": "noise", **settings}
    )
    table = step.process(pd.DataFrame({"text": [text]}), context).table
    return table["text"].tolist()[0]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("see https://a.md/x?y=1 now", "see now"),
        ("fire \U0001f525\U0001f525 here", "fire here"),
        ("vote #today for @someone ok", "vote for ok"),
        ("[id42|Ivan] wrote", "wrote"),
        ("card 4111 1111 1111 1111 end", "card end"),
        ("call +373 22 123 456 now", "call now"),
        ("in 2024 there were 150 cases", "in 2024 there were 150 cases"),
        (
            "on 2024-01-01 about 10 000 000 voted",
            "on 2024-01-01 about 10 000 000 voted",
        ),
        ("e-mail a@b.md stays", "e-mail a@b.md stays"),
    ],
)
def test_noise_is_removed_and_prose_with_numbers_is_kept(text, expected, context):
    assert _clean(text, context) == expected


def test_a_switch_set_false_keeps_what_it_names(context):
    assert _clean("vote #today", context, hashtags=False) == "vote #today"
