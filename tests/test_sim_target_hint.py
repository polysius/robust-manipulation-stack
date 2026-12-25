from types import SimpleNamespace

import numpy as np

from robust_manipulation.sim.imperfections import imperfection_stream
from robust_manipulation.sim.target_hint import target_hint

CENTER = np.array([0.5, 0.1, 0.04])


def _scene():
    """All target_hint reads of a scene: where the target's center of mass is."""
    return SimpleNamespace(data=SimpleNamespace(xipos=np.array([[0.0, 0.0, 0.0], CENTER])), target_body_id=1)


def test_the_hint_is_off_by_the_given_distance_on_the_table_plane():
    hint = target_hint(_scene(), np.random.default_rng([4, 1]), 0.02)

    assert np.isclose(np.linalg.norm(hint - CENTER), 0.02)
    assert hint[2] == CENTER[2]
    np.testing.assert_array_equal(target_hint(_scene(), np.random.default_rng([4, 1]), 0.0), CENTER)


def test_the_hint_depends_on_the_seed_alone():
    rng = np.random.default_rng([4, 1])
    first = target_hint(_scene(), rng, 0.02)
    rng.random(100)
    rng.spawn(3)

    np.testing.assert_array_equal(target_hint(_scene(), rng, 0.02), first)
    assert not np.allclose(target_hint(_scene(), np.random.default_rng([5, 1]), 0.02), first)


def test_drawing_a_hint_leaves_the_other_streams_alone():
    rng, untouched = np.random.default_rng([4, 1]), np.random.default_rng([4, 1])
    target_hint(_scene(), rng, 0.02)

    assert rng.random() == untouched.random()
    assert rng.spawn(1)[0].random() == untouched.spawn(1)[0].random()
    assert imperfection_stream(rng).random() == imperfection_stream(untouched).random()
