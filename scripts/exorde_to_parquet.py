"""Convert an Exorde export (a zip of jsonl.gz files) into one parquet file."""

import datetime as dt
import gzip
import json
import sys
import zipfile
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

TIME = pa.timestamp("ms", tz="UTC")
SCHEMA = pa.schema(
    [
        ("external_id", pa.string()),
        ("external_parent_id", pa.string()),
        ("text", pa.string()),
        ("title", pa.string()),
        ("url", pa.string()),
        ("domain", pa.string()),
        ("created_at", TIME),
        ("collected_at", TIME),
        ("language", pa.string()),
        ("author", pa.string()),
        ("doc_type", pa.string()),
        ("likes", pa.int64()),
        ("comments", pa.int64()),
        ("shares", pa.int64()),
        ("views", pa.int64()),
        ("followers", pa.int64()),
        ("verified", pa.bool_()),
        ("exorde_topic", pa.string()),
        ("exorde_keywords", pa.list_(pa.string())),
    ]
)
LIKES = ("likes", "like_count", "score")
COMMENTS = (
    "comment_count",
    "num_comments",
    "reply_count",
    "direct_reply_count",
    "replies",
)
VERIFIED = ("is_verified", "author_verified", "user_verified", "user_blue_verified")
DOC_TYPES = ("doc_type", "type", "data_type", "kind")
BATCH_ROWS = 100_000


def parse_time(value: str | None) -> dt.datetime | None:
    if not value:
        return None
    for layout in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return dt.datetime.strptime(value.strip(), layout).replace(tzinfo=dt.UTC)
        except ValueError:
            continue
    return None


def parse_int(value: object) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(float(str(value)))
    except ValueError:
        return None


def parse_bool(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return {"true": True, "false": False}.get(text)


def first(summary: Mapping[str, Any], keys: tuple[str, ...]) -> object:
    for key in keys:
        if summary.get(key) not in (None, ""):
            return summary[key]
    return None


def any_true(summary: Mapping[str, Any], keys: tuple[str, ...]) -> bool | None:
    values = [parse_bool(summary[key]) for key in keys if key in summary]
    known = [value for value in values if value is not None]
    return any(known) if known else None


def convert(row: Mapping[str, Any]) -> dict[str, Any]:
    try:
        summary = json.loads(row.get("summary") or "{}")
    except json.JSONDecodeError:
        summary = {}
    if not isinstance(summary, dict):
        summary = {}
    topic = row.get("analysis_classification_label")
    doc_type = first(summary, DOC_TYPES)
    return {
        "external_id": row.get("external_id"),
        "external_parent_id": row.get("external_parent_id"),
        "text": row.get("raw_content"),
        "title": row.get("title"),
        "url": row.get("url"),
        "domain": row.get("domain"),
        "created_at": parse_time(row.get("created_at")),
        "collected_at": parse_time(row.get("collected_at")),
        "language": row.get("language"),
        "author": row.get("author"),
        "doc_type": None if doc_type is None else str(doc_type).lower(),
        "likes": parse_int(first(summary, LIKES)),
        "comments": parse_int(first(summary, COMMENTS)),
        "shares": parse_int(summary.get("share_count")),
        "views": parse_int(summary.get("view_count")),
        "followers": parse_int(summary.get("user_followers_count")),
        "verified": any_true(summary, VERIFIED),
        "exorde_topic": topic.lower() if topic else None,
        "exorde_keywords": row.get("analysis_top_keywords"),
    }


def records(archive: Path) -> Iterator[dict[str, Any]]:
    with zipfile.ZipFile(archive) as zipped:
        for name in sorted(zipped.namelist()):
            if not name.endswith(".jsonl.gz"):
                continue
            with (
                zipped.open(name) as raw,
                gzip.open(raw, "rt", encoding="utf-8") as lines,
            ):
                for line in lines:
                    yield convert(json.loads(line))


def main(archive: Path, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with pq.ParquetWriter(output, SCHEMA) as writer:
        batch = []
        for row in records(archive):
            batch.append(row)
            if len(batch) == BATCH_ROWS:
                writer.write_table(pa.Table.from_pylist(batch, SCHEMA))
                batch = []
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, SCHEMA))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
