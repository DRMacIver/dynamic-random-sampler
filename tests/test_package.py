"""Tests of the package metadata."""

from importlib.metadata import version

import dynamic_random_sampler


def test_version_matches_installed_metadata() -> None:
    """The package reports the version it was installed as."""
    assert dynamic_random_sampler.__version__ == version("dynamic-random-sampler")
