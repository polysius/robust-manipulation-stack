from dataclasses import replace

from robust_manipulation.config import StackConfig, decided_stack
from robust_manipulation.evaluation.run import VARIANTS


def test_the_decided_stack_with_imperfections_is_the_measured_stack():
    # decisions.md measured it as the no-labels stack with the held grip force, with the
    # fingers then allowed into unknown space on the development seeds.
    decided = VARIANTS["decided-realistic"](StackConfig())
    measured = VARIANTS["fingers-in-unknown"](VARIANTS["no-labels-grip-force-35-realistic"](StackConfig()))

    assert decided == measured
    assert VARIANTS["decided-fingers-in-unknown-realistic"](StackConfig()) == decided


def test_regrasping_in_the_decided_stack_changes_only_the_number_of_attempts():
    decided = VARIANTS["decided-realistic"](StackConfig())
    regrasp = VARIANTS["decided-regrasp-realistic"](StackConfig())

    assert regrasp.regrasp.max_attempts == 3
    assert replace(regrasp, regrasp=decided.regrasp) == decided


def test_the_grip_force_variants_change_only_the_grip_force():
    decided = VARIANTS["decided-realistic"](StackConfig())
    for name, force in (("decided-spring-realistic", None), ("decided-grip-force-15-realistic", 15.0)):
        changed = VARIANTS[name](StackConfig())

        assert changed.gripper.grip_force == force
        assert replace(changed, gripper=decided.gripper) == decided


def test_the_decided_stack_leaves_the_defaults_and_the_cell_alone():
    default = StackConfig()
    decided = decided_stack()

    assert StackConfig() == default  # building it changed nothing shared
    assert decided.imperfections == default.imperfections
    assert decided.planner == default.planner
    assert decided.camera.self_calibrate and decided.camera.table_from_geometry
    assert decided.segmentation.geometric and decided.gripper.grip_force == 35.0
    assert decided.map.fingers_enter_unknown
    assert decided.map.unknown_policy == default.map.unknown_policy == "occupied"


def test_the_worse_cells_change_only_the_imperfections():
    for stack in ("default-realistic", "decided-realistic"):
        measured = VARIANTS[stack](StackConfig())
        worse = VARIANTS[f"{stack}-2x"](StackConfig())

        assert replace(worse, imperfections=measured.imperfections) == measured
        assert worse.imperfections.extrinsic_error_scale == 2
        assert worse.imperfections.table_tilt_degrees == 2 * measured.imperfections.table_tilt_degrees
        assert worse.imperfections.encoder_offset == tuple(
            2 * bound for bound in measured.imperfections.encoder_offset
        )


def test_the_low_grasp_variants_change_only_what_their_names_say():
    decided = VARIANTS["decided-realistic"](StackConfig())
    low = VARIANTS["decided-low-grasps-realistic"](StackConfig())
    assert low.map.fingers_to_table_plane
    assert replace(low, map=decided.map) == decided

    worse = VARIANTS["decided-realistic-2x"](StackConfig())
    low_worse = VARIANTS["decided-low-grasps-realistic-2x"](StackConfig())
    assert replace(low_worse, map=worse.map) == worse

    forces = (("decided-low-grasps-spring-realistic", None), ("decided-low-grasps-grip-force-15-realistic", 15.0))
    for name, force in forces:
        changed = VARIANTS[name](StackConfig())
        assert changed.gripper.grip_force == force
        assert replace(changed, gripper=low.gripper) == low


def test_the_noslip_variants_change_only_the_contact_solver():
    for name in ("decided", "decided-spring", "decided-grip-force-15", "decided-low-grasps"):
        base = VARIANTS[f"{name}-realistic"](StackConfig())
        noslip = VARIANTS[f"{name}-noslip-realistic"](StackConfig())

        assert base.physics.noslip_iterations == 0
        assert noslip.physics.noslip_iterations > 0
        assert replace(noslip, physics=base.physics) == base
