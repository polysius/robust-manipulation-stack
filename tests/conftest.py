import os

import pytest

# Render headless on Linux. Must be set before mujoco creates a renderer.
os.environ.setdefault("MUJOCO_GL", "egl")

from robust_manipulation import assets  # noqa: E402


def pytest_collection_modifyitems(config, items):
    """Skip simulation tests when the assets have not been fetched."""
    if assets.assets_available():
        return
    skip = pytest.mark.skip(reason="assets missing: run scripts/fetch_assets.py")
    for item in items:
        if "sim" in item.keywords:
            item.add_marker(skip)
