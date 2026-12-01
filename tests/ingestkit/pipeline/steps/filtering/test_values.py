"""`values_filtering` keeps a row only if every list lets it through."""

import pandas as pd

from ingestkit.pipeline.steps.base import StepFactory


def test_allowed_and_denied_lists_combine_and_report_what_each_column_dropped(context):
    table = pd.DataFrame(
        {
            "language": ["russian", "romanian", "english", "russian"],
            "source": ["t.me", "spam.md", "t.me", "t.me"],
            "id": [1, 2, 3, 4],
        }
    )
    step = StepFactory.from_config(
        {
            "kind": "values_filtering",
            "name": "lists",
            "allowed": {"language": ["russian", "romanian"]},
            "denied": {"source": ["spam.md"]},
        }
    )

    result = step.process(table, context)

    assert result.table["id"].tolist() == [1, 4]
    assert result.facts == {"dropped_by_column": {"language": 1, "source": 1}}


def test_an_empty_allowed_list_does_not_check_its_column(context):
    table = pd.DataFrame({"language": ["a", "b"]})
    step = StepFactory.from_config(
        {"kind": "values_filtering", "name": "lists", "allowed": {"language": []}}
    )

    assert len(step.process(table, context).table) == 2
