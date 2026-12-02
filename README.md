# ingestkit

Modular preprocessing of raw messages for topic clustering: a pipeline of small steps that names the columns, cleans
URLs and text, drops what a project does not want, splits long texts into chunks. Steps that translate or summarize with an LLM are there for a recipe of your own.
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

1. Name your raw messages in a project file (`configs/project/`): a parquet file, a folder of parquet files or a
   CSV file, and the names of its columns.
2. Run: `uv run ingestkit-run`, overriding anything Hydra-style:
   `uv run ingestkit-run chunking=semantic device=cuda run_name=baseline`.
3. Results land in `runs/<run_name>/`: the resolved `config.yaml` (secrets masked), `run.json` (git SHA, dirty flag,
   argv, start time), the prepared `messages.parquet`, `checkpoint.json` and `metadata/etl.json`, which says for each
   step how many rows went in and came out.
4. Before committing: `make check`.

Besides the output, a run keeps what the later steps overwrite, under `snapshots/`: the raw input
(`00_input.parquet`) and the table after chunking and after each step that calls an LLM (`keep_output` on any
step). The chunk `id` and `message_id` are in every table from the chunking step on, so a cleaned row can be joined
back to its text before cleaning or to its translation as the model gave it.

A run that died continues after its last finished step: `uv run ingestkit-run resume_from=runs/baseline`, with the
recipe and settings it started with. It writes into `runs/baseline/`; the new run directory only records the config.

## Pipeline

A run executes the steps of a recipe in order. Each step takes the messages table and hands on the next one. The
one recipe shipped, `default`, is an example to copy: it names the columns, drops messages without text, cleans
URLs, drops URL and source mismatches and URL duplicates, derives channels, applies the project's lists, selects
columns, chunks, prepends titles, collapses whitespace, removes noise and drops short texts. It calls no LLM; a
recipe of your own adds `translation_generative` or `summary_generative` steps where it needs them.

How the `split_into_chunks` step splits texts is a second choice, `chunking=<name>`:

| chunking | splits |
|---|---|
| `recursive` (default) | by size (`max_chunk_chars`, `overlap_chars`), at paragraphs, then lines, sentences and words |
| `semantic` | texts longer than `max_chunk_chars` where their topic shifts, found with an embedding model; slow without a GPU |
| `hierarchical` | by size at two levels (`level_chars`): a row per coarse chunk and per fine chunk, the fine ones naming their coarse one in `parent_id` |

What each step kind does: [CONTRIBUTING.md](CONTRIBUTING.md#families).

`make setup` installs every extra. What belongs to one data set is a third choice, `project=<name>`: the names of
its columns, the columns to keep, its allowed and denied values, its input file. Two are shipped: `articles` reads the
news articles of `data/articles_clean.parquet`, and `exorde` the Exorde social media export, converted once with
`uv run python scripts/exorde_to_parquet.py <export.zip> data/exorde.parquet`; copy one for other data.
After chunking, `id` identifies a chunk and is the same in every run; `message_id` and `chunk_index` say where it
came from.

Each generative step has an instruction of its own; `system_prompt` and `user_prompt` replace it, and both take
`{column}` fields, such as `user_prompt: "Translate this headline: {title}"`. The steps call a chat model through
litellm, so the provider is part of
`LLM_MODEL_NAME` in `.env`: `anthropic/<model>`, `gemini/<model>`, `openai/<model>`, or `openai/<model>` with
`LLM_BASE_URL` for a self-hosted OpenAI-compatible server. The key is `LLM_API_KEY`, or the provider's own variable
(`ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY`). The model must support forced tool calls.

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
| one data set (column names, kept columns, lists, input file) | `configs/project/<name>.yaml`, selected with `project=<name>` |
| the default itself | the schema, then `make configs` |

Secrets go in `.env`, never on the command line, reach configs as `${oc.env:NAME,null}` and are typed
`SecretStr | None = None` in the schema: only those fields are masked in a run's `config.yaml` and in the command
line that `run.json` records.
