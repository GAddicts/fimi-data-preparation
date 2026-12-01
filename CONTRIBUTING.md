# Contributing

How ingestkit is built and how to change it. Using it: [README.md](README.md).

The rules it follows, each with its check and, where it needs one, its reason, live in three places:

- [nuinashco/conventions](https://github.com/nuinashco/conventions/blob/main/GUIDE.md): the rules for every Python
  repo (LAY, ARC, TYP, STY, DOC, ERR, LOG, TST, RDOC, GIT and TOOL, except the IDs below). The `conventions` Claude
  Code plugin carries them as skills, with the `conventions-reviewer` and `descriptions-judge` subagents.
- [nuinashco/nuikit](https://github.com/nuinashco/nuikit/blob/main/docs/guide.md): the rules of the library this
  project builds on (FAM, CFG, ERR-1, ERR-2, LOG-1, LOG-3, RUN-1, RUN-2), carried by the `nuikit` plugin's skills.
- [.claude/rules/](.claude/rules/): the rules of [nuinashco/rnd-template](https://github.com/nuinashco/rnd-template),
  which made this project (LAY-4, LAY-7, ENV-1 to ENV-3, TST-5, RUN-3 to RUN-7, TOOL-3); `copier update` refreshes
  them.

## Architecture

```mermaid
flowchart TD
    subgraph project["ingestkit"]
        cli["cli/<br/>one module per console script"]:::side
        config["config.py<br/>entry config schemas"]:::pure
        subgraph pipeline["pipeline/"]
            builder["builder.py<br/>configs into steps, checked"]:::side
            runner["runner.py<br/>runs steps, checkpoints each"]:::side
            steps["steps/<br/>normalize, filter, chunk, generate"]:::side
            checkpoint["checkpoint.py<br/>finished steps and their table"]:::side
            tables["tables.py<br/>reads the input, writes whole files"]:::side
            builder --> runner --> steps
            runner --> checkpoint --> tables
            steps --> tables
        end
        llm["llm/<br/>client interface, litellm client"]:::side
        paths["paths.py<br/>repository paths"]:::side
        cli --> config --> builder
        steps --> llm
        cli --> paths
    end
    nuikit["nuikit<br/>config, configgen, registry, errors,<br/>logging, runs, seeding"]:::kit
    project --> nuikit
    pure["teal: decides, same input same output"]:::pure
    side["rust: acts on files, processes, network"]:::side
    kit["grey: the nuikit library, a dependency"]:::kit
    classDef pure fill:#d9f2ec,stroke:#1b7f6b,color:#0b3d33
    classDef side fill:#f8e3d8,stroke:#b4532a,color:#4a1f0c
    classDef kit fill:#ececec,stroke:#6b6b6b,color:#262626
```

The pipeline is a list of steps, and each takes the messages table and returns the next one: a step never changes
the table it was given. After every step the runner writes the table and `checkpoint.json`, which lists the finished
steps with their settings, so a run that died continues after its last finished step (`resume_from`). Inside a step
the deciding part is a plain function where there is one (`channel_url`, `chunk_spans`, `fill_template`,
`source_matches_url`, `split_text`, `split_levels`, `build_system_prompt`); the class around it reads the config and the table. Most steps touch no
file: only the semantic chunking step loads a model and the generative steps call the LLM and save their batches, so the
diagram colours `steps/` by those two. `checkpoint.py` decides which steps are finished (`count_finished`) beside the
functions that read and write the files. What a step needs
besides the table (its folder in the run directory, the LLM client) comes as the `StepContext` argument.

`ingestkit` holds this project's code and nothing else.

`nuikit` is the library every project from the template builds on: what schemas and families extend, and what an
entry point sets up before it runs. `[tool.uv.sources]` pins its release tag; `copier update` moves the pin when the
template moves to a new release, and fixes go to [nuinashco/nuikit](https://github.com/nuinashco/nuikit). Install
with uv: pip does not read `[tool.uv.sources]` and would look for nuikit and conventions-hooks on PyPI, where they
are not published.

## Import layers

Dependencies point down: `cli` > `config` > `pipeline` > `llm` > `paths`, and inside `pipeline`: `builder` >
`runner` > `steps | checkpoint` > `tables`. Any layer may import `nuikit`.
Two import-linter contracts in `pyproject.toml` enforce the two orders. Both are exhaustive, so a new subpackage
fails `make check` until it is placed in `layers`: a domain goes between `config` and `paths`, as a sibling of the
domains it doesn't import or in a layer above them, and a part of the pipeline goes in the `ingestkit.pipeline`
contract. A standalone subpackage (a proxy, a client) also gets a `forbidden`
contract that keeps it from importing the rest of the package except `paths` (ARC-1).

## Main run

```mermaid
sequenceDiagram
    participant run as cli/run.py
    participant nuikit
    participant builder as builder.build
    participant pipeline as Pipeline
    run->>nuikit: MainConfig.from_hydra(cfg) validates the composed config, each step by its kind
    run->>nuikit: configure_logging, then seed_everything
    run->>builder: makes every enabled step, checks packages, the input or the checkpoint, and the LLM
    run->>nuikit: start_run writes config.yaml and run.json into runs/run_name/
    run->>pipeline: execute(work_dir)
    loop each step the checkpoint has not finished
        pipeline->>pipeline: step.process, then the table, checkpoint.json and metadata/etl.json
    end
    pipeline->>pipeline: the last table is messages.parquet
```

A run that resumes (`resume_from=runs/<name>`) works in the directory of its checkpoint, while a new
`runs/<run_name>/` still gets `config.yaml` and `run.json`. The finished steps must be the first of the configured
ones, with the settings they ran with; anything else is refused before the run directory exists, as are missing
packages (naming every extra at once), a missing input, and an LLM that does not answer a forced tool call. The LLM
is only checked when a step that still has to run calls it. Only the table of the latest checkpoint is kept, except the tables of the steps that set `keep_output`
(the chunking and generative steps by default) and the copy of the input, which stay under `snapshots/`. A
generative step saves its own batches in `steps/<name>/`, so a run that dies inside it asks again only for the
texts that were not saved. A step that leaves no messages stops the run.

## Repository layout

```text
configs/                  Hydra YAML; generated files say so in their first line
  run.yaml                entry config of ingestkit-run: picks groups, holds this repo's choices
  defaults/run.yaml       every MainConfig setting with its default (generated)
  steps/<category>/<step>.yaml   every setting of one step kind with its default (generated)
  recipe/                 hand-written recipes: which steps, their names and order
  chunking/               hand-written: the kind and settings of the recipes' `split_into_chunks` step
  project/                hand-written: the column names, lists and input of one data set
  hydra/default.yaml      a run gets no Hydra files; the app writes runs/
src/ingestkit/
  cli/                    one module per console script: the composition roots
  config.py               entry config schemas + GENERATED (files `make configs` writes)
  pipeline/               everything a run is made of
    builder.py            PipelineConfig, InputConfig and build(), which turns them into a checked Pipeline
    runner.py             Pipeline: runs the steps in order, saves after each
    steps/                base.py (Step, StepConfig, StepFactory), templating.py, then one folder per category of step
    checkpoint.py         finished steps and the table they left
    tables.py             reads the input, writes parquet without torn files
  llm/                    LLMClient protocol and LLMConfig (base.py), the litellm client
  paths.py                repository paths, from the .project-root marker
tests/                    mirrors src/ module by module
  test_invariants.py      configs compose and are fresh, kinds build, import layers hold
  integration/            end to end, `-m integration`
scripts/                  exploratory or one-time runnables, never imported; rerun ones become cli/ commands
notebooks/                exploration only, outputs stripped; reference/ for third-party notebooks
.claude/                  settings.json enables the plugins; rules/ holds the template's rules
runs/ data/               gitignored
```

## Families

One family, the steps: `StepFactory` in `pipeline/steps/base.py`. A kind lives in
`pipeline/steps/<category>/<name>.py` and is named `<name>_<category>`; its mirror is
`configs/steps/<category>/<name>.yaml`, which `StepFactory.config_files` lists in place of a `config_group` (see
Deviations). Each category's `__init__.py` imports its modules, so importing `ingestkit.pipeline.steps` registers
every kind. A step is built from its config alone and gets the rest as arguments of `process`. `chunking/base.py`
and `generative/base.py` hold what the kinds of their category share: the settings, the table of chunks, and the
batches of LLM answers that are saved as they come. `templating.py` reads and fills the `{column}` templates of the
template step and of the generative steps' prompts.

| step kind | does | extra |
|---|---|---|
| `columns_normalizing` | renames columns, keeps the wanted ones, makes counts whole numbers | |
| `urls_normalizing` | strips `http(s)://`, `www.` and per-source URL parts | |
| `channels_normalizing` | adds `channel_url` and `channel_name` | |
| `template_normalizing` | writes a column from a template over other columns, such as `{title}: {text}` | |
| `whitespace_normalizing` | collapses runs of spaces and blank lines | |
| `noise_normalizing` | removes URLs, emojis, hashtags, mentions, user ids, card and phone numbers | |
| `missing_text_filtering` | drops messages without text | |
| `duplicates_filtering` | keeps one message per value of some columns | |
| `url_source_filtering` | drops messages whose URL is not on their source | |
| `values_filtering` | keeps messages by lists of allowed and denied values | |
| `query_filtering` | keeps the messages a pandas expression is true for | |
| `length_filtering` | drops texts with too few words or too many characters | |
| `recursive_chunking` | splits texts by size, with an optional overlap | |
| `hierarchical_chunking` | splits texts by size at several levels, each chunk naming its parent | |
| `semantic_chunking` | splits texts longer than `max_chunk_chars` where their topic shifts | `chunking` |
| `translation_generative` | translates texts with a chat model, saving every batch | `llm` |
| `summary_generative` | adds a short summary of each long text, saving every batch | `llm` |

## Extending

| to add | create | and |
|---|---|---|
| a step | `src/ingestkit/pipeline/steps/<category>/<name>.py`, kind `<name>_<category>`, with `extra` and `requires` if it needs an optional package | `make configs`; a new category also gets an `__init__.py` calling `import_submodules` and an import in `pipeline/steps/__init__.py` |
| a way to chunk | a step in `pipeline/steps/chunking/` whose config extends `ChunkingConfig`, and `configs/chunking/<name>.yaml` composing it as `steps.split_into_chunks` | select it with `chunking=<name>`; add it to `CHUNKINGS` in `tests/test_invariants.py` |
| a step that calls the LLM | a step in `pipeline/steps/generative/` that extends `GenerativeStep` and calls `generate` with its own two prompt templates, which the config's `system_prompt` and `user_prompt` replace | `make configs` |
| a project | `configs/project/<name>.yaml`, starting with `# @package _global_`: values under `pipeline.steps.<key>` and `input` | select it with `project=<name>`; add it to `PROJECTS` in `tests/test_invariants.py` |
| a recipe | `configs/recipe/<recipe>.yaml`, starting with `# @package pipeline` and composing `/steps/<category>/<step>@steps.<key>` | select it with `recipe=<recipe>`; add it to `RECIPES` in `tests/test_invariants.py` |
| an optional dependency | an extra in `[project.optional-dependencies]`, added to `all` | a module-level `lazy import` in the step |
| an entry config | a schema in `config.py` listed in `GENERATED` as `defaults/<command>.yaml`, and `configs/<command>.yaml` composing it | a `cli/<command>.py` and a console script |
| a setting | a field with a default on the schema, described only if its name leaves something open (DOC-7) | `make configs` |

`make configs` writes files and never removes one: after renaming or removing a kind, delete its
`configs/steps/<category>/<name>.yaml`.

## Tests

```bash
make test
make test-integration
```

`make test` runs the unit tests, in a few seconds; `make test-integration` runs the end-to-end ones, which carry the
`integration` marker. Fakes, not mocks (`unittest.mock` is banned by ruff). Each case covers a distinct behaviour;
child processes and servers only for what cannot be measured in process.

## Commits

Conventional Commits with the standard types (`feat fix docs refactor test build ci perf style chore revert`), an
optional scope, a lowercase imperative subject: one line, no articles, no body or trailers. Short-lived `<type>/<slug>`
branches, squash-merged. The commit-msg hooks check the type, the single line, its length, the lowercase start, the
final period and the articles. In an editor, write the subject on the first line: `conventional-pre-commit` refuses
one below git's comment lines and, where `core.commentChar` sets a comment character other than `#`, also one with no
blank line below it. PR descriptions follow `.github/pull_request_template.md`; `make github`, run once per repo with
the `gh` CLI, makes the squash commit the PR title alone.

## Deviations

- FAM-1 (nuikit): the step family groups its kinds in category folders (`normalizing/`, `filtering/`, `chunking/`,
  `generative/`) instead of a flat `items/`, as its sibling repository for topic modelling does: the grouping is by
  what a step does to the table, which a flat folder of seventeen kinds would lose.
- FAM-4 / CFG-3 (nuikit): step mirrors are written to `configs/steps/<category>/<step>.yaml`, named after the
  module, not to `configs/<group>/<kind>.yaml`, so the configs keep the category folders of the code.
- STY-5: step classes are named `<Name><Category>` (`SemanticChunking`, `ValuesFiltering`) without the `Step`
  suffix, as their kinds are named `<name>_<category>`; the base class says that each is a step. The generative
  ones read better the other way round (`GenerativeSummary`, kind `summary_generative`).
- ARC-8: optional and heavy packages are imported at module level with `lazy import` (PEP 810, Python 3.15), not
  inside functions, except litellm, which `check-conventions` lists as heavy and does not read `lazy`:
  `llm/litellm.py` imports it inside the functions that call it.
