# ingestkit

Modular preprocessing of raw messages for topic clustering: a pipeline of small steps that names the columns, cleans
URLs and text, drops what a project does not want, splits long texts into chunks and, if asked, translates them.
Its output is the `messages.parquet` that the topic-modelling pipeline reads.

How the code is built and how to change it: [CONTRIBUTING.md](CONTRIBUTING.md).

## Setup

```bash
make setup
cp .env.example .env
```

`make setup` installs the dependencies into `.venv` and the git hooks. After moving or renaming the folder, run
`rm -rf .venv && make setup`: the scripts in `.venv` name the old path.

`.claude/settings.json` turns on two Claude Code plugins, `conventions` and `nuikit`. Install them once per machine:

```text
/plugin marketplace add nuinashco/conventions
/plugin install conventions@nuinashco
/plugin install nuikit@nuinashco
```

The plugins follow the `main` branch of their repos and update themselves; only the Python packages are pinned
to release tags. A cloud session loads no plugins; there AGENTS.md sends Claude to the rules instead.

## Daily workflow

1. Put the raw messages at `data/raw_data.parquet` (a parquet file, a folder of parquet files or a CSV file), or
   point `input.path` at them.
2. Run: `uv run ingestkit-run`, overriding anything Hydra-style:
   `uv run ingestkit-run pipeline/recipe=translated device=cuda run_name=baseline`.
3. Results land in `runs/<run_name>/`: the resolved `config.yaml` (secrets masked), `run.json` (git SHA, dirty flag,
   argv, start time), the prepared `messages.parquet`, `checkpoint.json` and `metadata/etl.json`, which says for each
   step how many rows went in and came out.
4. Before committing: `make check`.

Besides the output, a run keeps what the later steps overwrite, under `snapshots/`: the raw input
(`00_input.parquet`) and the table after each slow step, chunking and translation by default (`keep_output` on any
step). The chunk `id` and `message_id` are in every table from the chunking step on, so a cleaned row can be joined
back to its text before cleaning or to its translation as the model gave it.

A run that died continues after its last finished step: `uv run ingestkit-run resume_from=runs/baseline`, with the
recipe and settings it started with. It writes into `runs/baseline/`; the new run directory only records the config.

## Pipeline

A run executes the steps of a recipe in order. Each step takes the messages table and hands on the next one.

| recipe | steps |
|---|---|
| `default` | name the columns, drop messages without text, clean URLs, drop URL and source mismatches and URL duplicates, derive channels, apply the project's lists, select columns, chunk, prepend titles, collapse whitespace, remove noise, drop short texts |
| `translated` | the same, with a translation to English before the noise step; `text` keeps the original and `translated_text` is cleaned |

| step kind | does | extra |
|---|---|---|
| `columns_normalizing` | renames columns, keeps the wanted ones, makes counts whole numbers | |
| `urls_normalizing` | strips `http(s)://`, `www.` and per-source URL parts | |
| `channels_normalizing` | adds `channel_url` and `channel_name` | |
| `title_normalizing` | puts the title before the text unless it is already there | |
| `whitespace_normalizing` | collapses runs of spaces and blank lines | |
| `noise_normalizing` | removes URLs, emojis, hashtags, mentions, user ids, card and phone numbers | |
| `missing_text_filtering` | drops messages without text | |
| `duplicates_filtering` | keeps one message per value of some columns | |
| `url_source_filtering` | drops messages whose URL is not on their source | |
| `values_filtering` | keeps messages by lists of allowed and denied values | |
| `query_filtering` | keeps the messages a pandas expression is true for | |
| `length_filtering` | drops texts with too few words or too many characters | |
| `semantic_chunking` | splits texts longer than `max_chunk_chars` where their topic shifts | `chunking` |
| `llm_translating` | translates texts with a chat model, saving every batch | `llm` |

`make setup` installs every extra. The default recipe expects the column names of a SemanticForce export
(`fullText`, `pubTime`, `groupName`, ...): for other data, change `pipeline.steps.columns.rename` in
`configs/run.yaml`, where a project's lists (`pipeline.steps.lists.allowed.language`, ...) also go. After chunking,
`id` identifies a chunk and is the same in every run; `message_id` and `chunk_index` say where it came from.

The `translated` recipe needs `LLM_MODEL_NAME` and `LLM_API_KEY` in `.env` (`LLM_BASE_URL` for an OpenAI-compatible
endpoint) and a model that supports forced tool calls.

## Commands

| command | does |
|---|---|
| `uv run ingestkit-run` | validate the config, seed, start a run directory and run the pipeline in it |
| `uv run ingestkit-configs` | regenerate `configs/` from the config schemas (`--check` only reports) |
| `make help` | list every make target |

## Configs

`configs/defaults/run.yaml` lists every setting with its default, commented where the options or meaning are not
obvious. It is generated from the schema in `src/ingestkit/config.py`, so it is never edited.
To change a value:

| for | edit |
|---|---|
| one run | `key=value` on the command line; the run directory records it |
| every run of this repo | `configs/run.yaml`, the entry config, below its `defaults:` list |
| the default itself | the schema, then `make configs` |

Secrets go in `.env`, never on the command line, reach configs as `${oc.env:NAME,null}` and are typed
`SecretStr | None = None` in the schema: only those fields are masked in a run's `config.yaml` and in the command
line that `run.json` records.
