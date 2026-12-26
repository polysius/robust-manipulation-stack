"""Replay sensing and grasp planning, without execution, with and without shape completion.

    python scripts/replay_shape_completion.py --first-seed 200 --trials 40 --out replay.jsonl

Per scene it records the grasp each variant would execute first, the chosen
symmetry plane, and how far the middle of the seen and of the completed cloud is
from the middle of the target. That last part reads the true mesh, so this is
for analysis only: nothing in the stack may.
"""

from __future__ import annotations

import argparse
import copy
import json
import multiprocessing
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

from robust_manipulation.config import StackConfig
from robust_manipulation.evaluation.run import SCENE_TYPES, VARIANTS
from robust_manipulation.grasping.cloud import robust_bounds, voxel_downsample
from robust_manipulation.grasping.shape_completion import best_symmetry_plane, complete_by_symmetry
from robust_manipulation.pipeline import propose_plan, sense
from robust_manipulation.planning.robot_model import PandaModel, geom_surface
from robust_manipulation.sim.execution import Executor
from robust_manipulation.sim.imperfections import imperfection_stream
from robust_manipulation.sim.scene import COLLISION_GROUP, Scene, build_scene, sample_scene_spec

_robot: PandaModel | None = None


def true_middle(scene: Scene) -> np.ndarray:
    """The middle of the target's true footprint, (x, y)."""
    model, data = scene.model, scene.data
    vertices = []
    for geom in range(model.ngeom):
        if model.geom_bodyid[geom] == scene.target_body_id and model.geom_group[geom] == COLLISION_GROUP:
            local, _ = geom_surface(model, geom)
            vertices.append(data.geom_xpos[geom] + local @ data.geom_xmat[geom].reshape(3, 3).T)
    footprint = np.vstack(vertices)[:, :2]
    return (footprint.min(axis=0) + footprint.max(axis=0)) / 2


def cloud_middle(points: np.ndarray) -> np.ndarray:
    low, high = robust_bounds(points[:, :2])
    return (low + high) / 2


def completion_fields(perception, config: StackConfig, truth: np.ndarray) -> dict:
    voxel = config.grasp.downsample_voxel
    viewpoint = perception.camera_positions.mean(axis=0)
    seen = voxel_downsample(perception.target_points, voxel)
    plane = best_symmetry_plane(seen, perception.frames, viewpoint)
    completed = complete_by_symmetry(perception.target_points, perception.frames, viewpoint, voxel)
    view = (seen.mean(axis=0) - viewpoint)[:2]
    turn = np.arctan2(plane.normal[1], plane.normal[0]) - np.arctan2(view[1], view[0])
    return {
        "middle_error_seen": float(np.linalg.norm(cloud_middle(seen) - truth)),
        "middle_error_completed": float(np.linalg.norm(cloud_middle(completed) - truth)),
        "plane_angle_degrees": float(np.degrees((turn + np.pi) % (2 * np.pi) - np.pi)),
        "plane_offset": float(plane.offset - seen.mean(axis=0) @ plane.normal),
    }


def first_grasp(proposal) -> dict | None:
    """The grasp that would be executed, None if nothing could be planned."""
    if proposal.plan is None:
        return None
    candidate = proposal.plan.candidate
    return {
        "position": candidate.position.tolist(),
        "rotation": candidate.rotation.tolist(),
        "width": candidate.width,
    }


def replay(job: tuple[str, int]) -> dict:
    global _robot
    _robot = _robot or PandaModel()
    scene_type, seed = job
    config = StackConfig()
    spec = sample_scene_spec(np.random.default_rng(seed), config, **SCENE_TYPES[scene_type])
    # The same streams and order of steps as run_job and run_trial.
    rng = np.random.default_rng([seed, 1])
    scene = build_scene(spec, config, imperfection_stream(rng))
    Executor(scene)
    perception = sense(scene, config, rng)

    record = {"scene_type": scene_type, "seed": seed, "target": spec.target}
    if len(perception.target_points) == 0:
        return record
    record |= completion_fields(perception, config, true_middle(scene))
    q_start = perception.frames[-1].arm_qpos
    for variant in ("default", "symmetry-completion"):
        proposal = propose_plan(
            _robot, VARIANTS[variant](config), perception, q_start, copy.deepcopy(rng), {}, []
        )
        record[variant] = first_grasp(proposal)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--first-seed", type=int, required=True)
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    jobs = [
        (scene_type, seed)
        for scene_type in SCENE_TYPES
        for seed in range(args.first_seed, args.first_seed + args.trials)
    ]
    context = multiprocessing.get_context("spawn")
    with context.Pool(args.workers) as pool, args.out.open("w") as out:
        for record in pool.imap(replay, jobs):
            out.write(json.dumps(record) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
