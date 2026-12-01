"""`whitespace_normalizing` changes only whitespace."""

import pandas as pd

from ingestkit.pipeline.steps.normalizing.whitespace import collapse_whitespace


def test_collapse_whitespace_leaves_single_spaces_and_single_newlines():
    texts = pd.Series(["  a \t b\r\n\r\n c  \n", "plain"])

    assert collapse_whitespace(texts).tolist() == ["a b\nc", "plain"]


def test_collapse_whitespace_keeps_every_other_character():
    text = "Buna,   lume!\n\n\nSalut."

    collapsed = collapse_whitespace(pd.Series([text])).tolist()[0]

    assert collapsed.split() == text.split()
