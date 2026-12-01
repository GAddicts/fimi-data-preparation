"""Tables are read from parquet or CSV and written whole."""

import pandas as pd
import pytest

from nuikit.errors import ConfigError

from ingestkit.pipeline import tables

TABLE = pd.DataFrame({"id": [1, 2], "text": ["a", "b"]})


def test_a_table_is_read_back_from_a_file_a_folder_of_parts_and_a_csv(tmp_path):
    tables.write(TABLE, tmp_path / "one.parquet")
    tables.write(TABLE.iloc[:1], tmp_path / "parts" / "part-0.parquet")
    tables.write(TABLE.iloc[1:], tmp_path / "parts" / "part-1.parquet")
    TABLE.to_csv(tmp_path / "one.csv", index=False)

    for name in ("one.parquet", "parts", "one.csv"):
        tables.check_readable(tmp_path / name)
        pd.testing.assert_frame_equal(tables.read(tmp_path / name), TABLE)


def test_a_folder_without_parquet_files_is_a_config_error(tmp_path):
    with pytest.raises(ConfigError, match="holds no parquet file"):
        tables.check_readable(tmp_path)


def test_write_leaves_no_partial_file(tmp_path):
    tables.write(TABLE, tmp_path / "deep" / "one.parquet")

    assert [p.name for p in (tmp_path / "deep").iterdir()] == ["one.parquet"]


@pytest.mark.parametrize(
    ("name", "message"), [("no.parquet", "does not exist"), ("a.txt", "neither")]
)
def test_an_input_that_cannot_be_read_is_a_config_error(name, message, tmp_path):
    (tmp_path / "a.txt").write_text("x", encoding="utf-8")

    with pytest.raises(ConfigError, match=message):
        tables.check_readable(tmp_path / name)
