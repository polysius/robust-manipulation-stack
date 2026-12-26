import numpy as np

from robust_manipulation.evaluation.segment_score import SegmentScore, score_segment

TABLE, TARGET, OTHER = 0, 1, 2


def test_counts_hits_misses_and_merged_points():
    labels = np.array([TARGET, TARGET, TARGET, TARGET, OTHER, TABLE])
    segmented = np.array([True, True, True, False, True, True])

    score = score_segment(segmented, labels, TARGET, [TARGET, OTHER])

    assert score == SegmentScore(precision=3 / 5, recall=3 / 4, merged=True, other_share=1 / 5)


def test_table_points_are_not_a_merge():
    labels = np.array([TARGET, TABLE])

    score = score_segment(np.array([True, True]), labels, TARGET, [TARGET, OTHER])

    assert not score.merged and score.precision == 0.5


def test_an_empty_segment_has_no_precision():
    score = score_segment(np.array([False]), np.array([TARGET]), TARGET, [TARGET])

    assert score == SegmentScore(precision=None, recall=0.0, merged=False, other_share=None)
