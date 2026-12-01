"""Repository-wide invariants: configs, import layers and model pins hold."""

from typing import Any, cast

import pytest
from hydra import compose, initialize_config_dir
from importlinter.cli import lint_imports
from omegaconf import OmegaConf

from nuikit import configgen, registry

from ingestkit import paths
from ingestkit.config import GENERATED, MainConfig
from ingestkit.pipeline.steps.base import StepFactory

MIRRORS = [f for f in GENERATED if f.path.startswith("defaults/")]
RECIPES = ["default", "translated", "summarized"]
CHUNKINGS = ["recursive", "semantic", "hierarchical"]


@pytest.mark.parametrize("mirror", MIRRORS, ids=lambda f: f.path)
def test_entry_config_composes_its_mirror_and_validates(mirror):
    entry = mirror.path.removeprefix("defaults/").removesuffix(".yaml")
    with initialize_config_dir(str(paths.CONFIGS_DIR)):
        cfg = compose(config_name=entry)

    mirror.schema.from_hydra(cfg)
    assert set(OmegaConf.load(paths.CONFIGS_DIR / mirror.path)) <= set(cfg)


def test_generated_configs_are_fresh():
    files = [*GENERATED, *registry.config_files("ingestkit")]

    assert configgen.stale(files, paths.CONFIGS_DIR) == [], "run `make configs`"


def test_every_kind_builds_from_its_generated_yaml_once_required_fields_are_set():
    for kind in StepFactory.list_registered():
        yaml = OmegaConf.load(paths.CONFIGS_DIR / StepFactory.config_path(kind))
        for key in OmegaConf.missing_keys(yaml):
            OmegaConf.update(yaml, key, "placeholder")
        data = OmegaConf.to_container(yaml, resolve=True)
        StepFactory.from_config(cast("dict[str, Any]", data))


def _shipped(recipe: str, chunking: str = "recursive") -> MainConfig:
    overrides = [f"pipeline/recipe={recipe}", f"pipeline/chunking={chunking}"]
    with initialize_config_dir(str(paths.CONFIGS_DIR)):
        cfg = compose(config_name="run", overrides=overrides)
    return MainConfig.from_hydra(cfg)


@pytest.mark.parametrize("recipe", RECIPES)
def test_every_recipe_composes_and_runs_each_step_it_defines(recipe):
    pipeline = _shipped(recipe).pipeline

    assert pipeline.execution_order == list(pipeline.steps)


@pytest.mark.parametrize("chunking", CHUNKINGS)
def test_every_chunking_defines_the_chunks_step_of_the_recipes(chunking):
    pipeline = _shipped("default", chunking).pipeline

    assert pipeline.steps["chunks"].kind == f"{chunking}_chunking"


@pytest.mark.parametrize("chunking", CHUNKINGS)
def test_every_shipped_model_is_pinned_to_a_commit(chunking):
    steps: Any = _shipped("default", chunking).pipeline.steps.values()

    revisions = [s.model_revision for s in steps if hasattr(s, "model_revision")]

    assert len(revisions) == (chunking == "semantic")
    assert all(len(revision) == 40 for revision in revisions)


def test_only_the_default_recipe_calls_no_llm():
    assert [_shipped(name).pipeline.uses_llm for name in RECIPES] == [False, True, True]


def test_import_layers_hold():
    assert lint_imports() == 0
