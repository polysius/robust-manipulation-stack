"""Download the Panda model and the YCB meshes into the asset cache.

Usage:
    python scripts/fetch_assets.py              # robot model and meshes
    python scripts/fetch_assets.py --decompose  # also CoACD parts for concave objects (minutes)

Safe to run again: anything already present is skipped.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robust_manipulation import assets  # noqa: E402


def fetch_panda() -> None:
    target = assets.menagerie_dir()
    if assets.panda_xml().exists():
        print(f"panda: present at {assets.panda_dir()}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    # A sparse, blob-less clone downloads only the Panda folder, then pins the commit.
    run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", assets.MENAGERIE_URL, str(target)])
    run(["git", "-C", str(target), "sparse-checkout", "set", "franka_emika_panda"])
    run(["git", "-C", str(target), "fetch", "--depth", "1", "origin", assets.MENAGERIE_COMMIT])
    run(["git", "-C", str(target), "checkout", "--quiet", assets.MENAGERIE_COMMIT])
    print(f"panda: fetched at {assets.MENAGERIE_COMMIT[:7]}")


def fetch_ycb(name: str) -> None:
    if assets.ycb_mesh(name).exists():
        print(f"{name}: present")
        return
    folder = assets.ycb_dir(name).parent
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / f"{name}.tgz"
    urllib.request.urlretrieve(assets.YCB_URL.format(name=name), archive)
    with tarfile.open(archive) as tar:
        # The archive holds <name>/google_16k/...; the data filter blocks paths that escape the folder.
        tar.extractall(folder, filter="data")
    archive.unlink()
    print(f"{name}: fetched")


def decompose(name: str) -> None:
    """Split a concave mesh into convex parts, since MuJoCo collides each mesh as its hull."""
    if assets.ycb_convex_parts(name):
        print(f"{name}: convex parts present")
        return
    import coacd
    import trimesh

    mesh = trimesh.load(assets.ycb_mesh(name), force="mesh")
    parts = coacd.run_coacd(coacd.Mesh(mesh.vertices, mesh.faces), threshold=0.05)
    out = assets.ycb_dir(name) / "convex_parts"
    out.mkdir(exist_ok=True)
    for index, (vertices, faces) in enumerate(parts):
        trimesh.Trimesh(vertices, faces).export(out / f"part_{index:03d}.obj")
    print(f"{name}: {len(parts)} convex parts")


def run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--decompose", action="store_true", help="run CoACD on the concave objects")
    args = parser.parse_args()

    print(f"asset folder: {assets.asset_dir()}")
    fetch_panda()
    names = assets.YCB_OBJECTS + assets.HELD_OUT_YCB_OBJECTS + assets.CONFIRMATION_YCB_OBJECTS
    for name in names:
        fetch_ycb(name)
    if args.decompose:
        for name in assets.CONCAVE_OBJECTS:
            decompose(name)


if __name__ == "__main__":
    main()
