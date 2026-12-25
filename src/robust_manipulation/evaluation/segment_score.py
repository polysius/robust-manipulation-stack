"""How good a geometric segment of the target was, judged by the simulator's labels."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SegmentScore:
    precision: float | None  # share of the segmented points that are the target's; None if none were
    recall: float | None  # share of the target's points that were segmented; None if none were seen
    merged: bool  # the segment holds points of another object
    other_share: float | None  # share of the segmented points on other objects, None like precision


def score_segment(
    segmented: np.ndarray,
    point_body_ids: np.ndarray,
    target_body_id: int,
    object_body_ids: Iterable[int],
) -> SegmentScore:
    """Score the mask `segmented` (N,) over points labeled with `point_body_ids` (N,).

    The table is not an object, so table points lower the precision without
    counting as a merge.
    """
    on_target = point_body_ids == target_body_id
    others = [body for body in object_body_ids if body != target_body_id]
    on_other = segmented & np.isin(point_body_ids, others)
    count = int(segmented.sum())
    hits = int((segmented & on_target).sum())
    return SegmentScore(
        precision=hits / count if count else None,
        recall=hits / int(on_target.sum()) if on_target.any() else None,
        merged=bool(on_other.any()),
        other_share=int(on_other.sum()) / count if count else None,
    )
