"""Where the fetched robot model and object meshes live.

The assets are downloaded by scripts/fetch_assets.py and never committed (D4).
They go to a cache folder outside the repository so every git worktree shares
one copy. Set RMS_ASSET_DIR to put them somewhere else.
"""

from __future__ import annotations

import os
from pathlib import Path

MENAGERIE_URL = "https://github.com/google-deepmind/mujoco_menagerie.git"
MENAGERIE_COMMIT = "0b8773ab17a2472e819ac366cd9f73d4df352435"
YCB_URL = "https://ycb-benchmarks.s3.amazonaws.com/data/google/{name}_google_16k.tgz"

# Objects for the first scenes: graspable targets, tall occluders, and one concave object.
YCB_OBJECTS = (
    "003_cracker_box",
    "004_sugar_box",
    "005_tomato_soup_can",
    "006_mustard_bottle",
    "010_potted_meat_can",
    "021_bleach_cleanser",
    "025_mug",
    "061_foam_brick",
)
# MuJoCo collides a mesh as its convex hull, so these get CoACD convex parts (D4).
CONCAVE_OBJECTS = ("025_mug",)


def asset_dir() -> Path:
    default = Path.home() / ".cache" / "robust_manipulation"
    return Path(os.environ.get("RMS_ASSET_DIR", default))


def menagerie_dir() -> Path:
    return asset_dir() / "mujoco_menagerie"


def panda_dir() -> Path:
    return menagerie_dir() / "franka_emika_panda"


def panda_xml() -> Path:
    """The Panda arm with its hand, without a floor or lights."""
    return panda_dir() / "panda.xml"


def ycb_dir(name: str) -> Path:
    return asset_dir() / "ycb" / name


def ycb_mesh(name: str) -> Path:
    return ycb_dir(name) / "google_16k" / "textured.obj"


def ycb_convex_parts(name: str) -> list[Path]:
    """CoACD parts for a concave object, or an empty list if it was not decomposed."""
    return sorted((ycb_dir(name) / "convex_parts").glob("part_*.obj"))


def assets_available() -> bool:
    return panda_xml().exists() and all(ycb_mesh(name).exists() for name in YCB_OBJECTS)
