"""The grasps to try on the target, in order, by the configured strategy.

"ranked" is the stack. The other two are baselines that say what it buys:
"unranked" keeps the sampling and drops the ranking, and "centroid" drops both.
"""

from __future__ import annotations

import numpy as np

from robust_manipulation.config import GraspConfig
from robust_manipulation.data import GraspCandidate

from .pca_grasps import centroid_grasps, generate_candidates
from .scoring import rank_candidates


def propose_grasps(
    points: np.ndarray,
    config: GraspConfig,
    camera_positions: np.ndarray,
    rng: np.random.Generator,
) -> list[GraspCandidate]:
    """Candidates for the target's points, the first to try first."""
    if config.strategy == "centroid":
        return centroid_grasps(points, config)
    if config.strategy not in ("ranked", "unranked"):
        raise ValueError(f"unknown grasp strategy: {config.strategy!r}")

    candidates = generate_candidates(points, config, camera_positions)
    ranked = rank_candidates(candidates, points, rng, config=config)
    if config.strategy == "ranked":
        return ranked
    # The ranking still runs above so that it uses up the same draws from the
    # trial's stream, and planning then draws what it would have drawn. The order
    # comes from a child stream, which leaves the trial's stream where it is.
    order = rng.spawn(1)[0].permutation(len(candidates))
    return [candidates[index] for index in order]
