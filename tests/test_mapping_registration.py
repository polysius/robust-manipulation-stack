import numpy as np
from scipy.spatial.transform import Rotation

from robust_manipulation.mapping.registration import register_clouds

FRONT_CAMERA = np.array([1.45, 0.0, 0.80])
SIDE_CAMERA = np.array([0.55, -1.10, 0.80])


def _face(rng, center, half_sizes, count=3000):
    """Noisy samples of a flat rectangle; the zero half size is its normal direction."""
    half_sizes = np.asarray(half_sizes)
    points = center + rng.uniform(-1.0, 1.0, (count, 3)) * half_sizes
    return points + np.where(half_sizes == 0, rng.normal(0.0, 0.001, (count, 3)), 0.0)


def _table_and_box(rng):
    """A table with a box on it: its top and the two sides both cameras see."""
    return np.vstack(
        [
            _face(rng, [0.55, 0.0, 0.0], [0.25, 0.25, 0.0], count=20000),
            _face(rng, [0.50, 0.0, 0.15], [0.05, 0.05, 0.0]),
            _face(rng, [0.55, 0.0, 0.075], [0.0, 0.05, 0.075]),
            _face(rng, [0.50, -0.05, 0.075], [0.05, 0.0, 0.075]),
        ]
    )


def _register(moving, reference):
    return register_clouds(moving, SIDE_CAMERA, reference, FRONT_CAMERA)


def test_registration_recovers_a_small_rigid_offset():
    rng = np.random.default_rng(0)
    reference, surface = _table_and_box(rng), _table_and_box(rng)
    offset_rotation = Rotation.from_euler("xyz", [0.6, -0.5, 0.8], degrees=True).as_matrix()
    offset = np.array([0.012, -0.008, 0.006])
    moving = surface @ offset_rotation.T + offset

    rotation, translation = _register(moving, reference)

    corrected = moving @ rotation.T + translation
    assert np.abs(corrected - surface).max() < 0.002


def test_registration_does_not_slide_along_a_bare_table():
    rng = np.random.default_rng(0)
    table = lambda: _face(rng, [0.55, 0.0, 0.0], [0.25, 0.25, 0.0], count=20000)
    reference, moving = table(), table() + [0.0, 0.0, 0.01]

    rotation, translation = _register(moving, reference)

    corrected = moving @ rotation.T + translation
    assert np.abs(corrected[:, 2]).mean() < 0.002
    assert np.linalg.norm((corrected - moving)[:, :2], axis=1).max() < 0.005


def test_clouds_that_do_not_overlap_are_left_alone():
    rng = np.random.default_rng(0)
    reference = _table_and_box(rng)

    rotation, translation = _register(reference + [0.0, 0.0, 0.5], reference)

    np.testing.assert_array_equal(rotation, np.eye(3))
    np.testing.assert_array_equal(translation, np.zeros(3))
