"""`ingestkit-run`: run the preparation pipeline of the composed config.

Usage:

    ingestkit-run                              # configs/run.yaml
    ingestkit-run chunking=semantic            # another way to split texts
    ingestkit-run resume_from=runs/baseline    # continue a run that died

Writes runs/<run_name>/ with the resolved config and its provenance, the prepared
messages.parquet, checkpoint.json and metadata/etl.json. A run that resumes writes
the last three where its checkpoint is.
"""

import logging

import hydra
import rootutils
import structlog
from omegaconf import DictConfig

from nuikit import runs, seeding
from nuikit.errors import cli_boundary
from nuikit.logging import configure_logging

from ingestkit import paths
from ingestkit.config import MainConfig
from ingestkit.llm import litellm
from ingestkit.pipeline import builder

# Loads .env and sets PROJECT_ROOT for ${oc.env:...} in configs.
rootutils.setup_root(__file__, indicator=".project-root")

# Libraries that log every HTTP request at info level.
QUIET_LOGGERS = ("httpx", "urllib3")
# Loggers of litellm, which warns about its own bookkeeping on every batch, twice.
ERRORS_ONLY_LOGGERS = ("LiteLLM", "LiteLLM Router", "LiteLLM Proxy")

log = structlog.stdlib.get_logger()


@hydra.main(config_path=str(paths.CONFIGS_DIR), config_name="run")
@cli_boundary
def main(dict_cfg: DictConfig) -> None:
    cfg = MainConfig.from_hydra(dict_cfg)
    configure_logging(level=cfg.log_level, fmt=cfg.log_format)
    for name in QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    for name in ERRORS_ONLY_LOGGERS:
        logging.getLogger(name).setLevel(logging.ERROR)
    seeding.seed_everything(cfg.seed, deterministic=cfg.deterministic)

    # Built before the run directory exists: a step that cannot be built, a missing
    # input or a checkpoint that does not fit leaves no run.
    llm = litellm.from_config(cfg.llm) if cfg.pipeline.uses_llm else None
    pipeline = builder.build(
        cfg.pipeline, cfg.input, llm=llm, resume_from=cfg.resume_from
    )

    run_dir = runs.start_run(
        cfg, name=cfg.run_name, runs_dir=paths.RUNS_DIR, repo=paths.ROOT
    )
    work_dir = cfg.resume_from or run_dir
    log.info("run_started", work_dir=str(work_dir), seed=cfg.seed)
    pipeline.execute(work_dir)
