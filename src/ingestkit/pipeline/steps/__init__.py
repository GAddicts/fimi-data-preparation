"""Pipeline steps, a subpackage per category; importing the package registers them."""

from ingestkit.pipeline.steps import chunking as chunking
from ingestkit.pipeline.steps import filtering as filtering
from ingestkit.pipeline.steps import generative as generative
from ingestkit.pipeline.steps import normalizing as normalizing
