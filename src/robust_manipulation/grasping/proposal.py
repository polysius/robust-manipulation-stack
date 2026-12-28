"""The grasps to try on the target, in order, by the configured strategy.

"ranked" is the stack. The other two are baselines that say what it buys:
"unranked" keeps the sampling and drops the ranking, and "centroid" drops both.
Any of them can work on a cloud completed by mirror symmetry (shape_completion).
"""

from __future__ import annotations

import numpy as np

from robust_manipulation.config import GraspConfig
from robust_manipulation.data import GraspCandidate, SensorFrame

from .pca_grasps import centroid_grasps, generate_candidates, spends_width_margin
from .scoring import rank_candidates
from .shape_completion import complete_by_symmetry


def propose_grasps(
    points: np.ndarray,
    config: GraspConfig,
    camera_positions: np.ndarray,
    rng: np.random.Generator,
    frames: list[SensorFrame] = (),
) -> list[GraspCandidate]:
    """Candidates for the target's points, the first to try first.

    `frames` are the depth images the points come from. Only shape completion
    reads them.
    """
    if config.symmetry_completion:
        # One viewing direction for several cameras: the one from their middle.
        viewpoint = np.atleast_2d(camera_positions).mean(axis=0)
        points = complete_by_symmetry(points, list(frames), viewpoint, config.downsample_voxel)
    if config.strategy == "centroid":
        return centroid_grasps(points, config)
    if config.strategy not in ("ranked", "unranked"):
        raise ValueError(f"unknown grasp strategy: {config.strategy!r}")

    candidates = generate_candidates(points, config, camera_positions)
    ranked = _rank_tight_fits_last(candidates, points, config, rng)
    if config.strategy == "ranked":
        return ranked
    # The ranking still runs above so that it uses up the same draws from the
    # trial's stream, and planning then draws what it would have drawn. The order
    # comes from a child stream, which leaves the trial's stream where it is.
    order = rng.spawn(1)[0].permutation(len(candidates))
    return [candidates[index] for index in order]


def _rank_tight_fits_last(
    candidates: list[GraspCandidate],
    points: np.ndarray,
    config: GraspConfig,
    rng: np.random.Generator,
) -> list[GraspCandidate]:
    """Best first, but a grasp that spends the fingers' spare room only after all others.

    Only padding_may_use_margin yields such grasps. They are a last resort, and
    are ranked on a child stream so that the other grasps, and the plan found
    among them, stay what they are without the flag.
    """
    roomy = [c for c in candidates if not spends_width_margin(c, config)]
    tight = [c for c in candidates if spends_width_margin(c, config)]
    ranked = rank_candidates(roomy, points, rng, config=config)
    if tight:
        ranked += rank_candidates(tight, points, rng.spawn(1)[0], config=config)
    return ranked
