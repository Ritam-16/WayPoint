"""Smoke test: version and settings load."""

from waypoint import __version__
from waypoint.config import settings


def test_version():
    assert __version__ == "0.1.0"


def test_settings_load():
    assert settings.env in {"dev", "prod", "test"}
    assert settings.retrieval_top_k >= settings.rerank_top_k