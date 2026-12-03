"""Dynamic Random Sampler - Python bindings for Rust implementation."""

from collections.abc import MutableMapping, MutableSequence
from importlib.metadata import version

from dynamic_random_sampler.dynamic_random_sampler import (  # type: ignore[import-not-found]
    SamplerDict,
    SamplerList,
    _likelihood_test,
)

# Register with collections.abc abstract base classes
MutableSequence.register(SamplerList)
MutableMapping.register(SamplerDict)

__version__ = version("dynamic-random-sampler")
__all__ = ["SamplerDict", "SamplerList", "_likelihood_test"]
