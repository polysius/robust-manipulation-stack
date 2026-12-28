from dataclasses import replace

from robust_manipulation.config import StackConfig, decided_stack
from robust_manipulation.evaluation.run import VARIANTS


def test_the_decided_stack_with_imperfections_is_the_measured_stack():
    # decisions.md measured it as the no-labels stack with the held grip force, with the
    # fingers then allowed into unknown space on the development seeds. The grip study
    # then lowered the force from 35 N to 15 N.
    decided = VARIANTS["decided-realistic"](StackConfig())
    measured = VARIANTS["fingers-in-unknown"](VARIANTS["no-labels-grip-force-35-realistic"](StackConfig()))

    assert VARIANTS["decided-realistic-grip-force-35"](StackConfig()) == measured
    assert replace(decided, gripper=measured.gripper) == measured
    assert VARIANTS["decided-fingers-in-unknown-realistic"](StackConfig()) == decided


def test_regrasping_in_the_decided_stack_changes_only_the_number_of_attempts():
    decided = VARIANTS["decided-realistic"](StackConfig())
    regrasp = VARIANTS["decided-regrasp-realistic"](StackConfig())

    assert regrasp.regrasp.max_attempts == 3
    assert replace(regrasp, regrasp=decided.regrasp) == decided


def test_the_grip_force_variants_change_only_the_grip_force():
    decided = VARIANTS["decided-realistic"](StackConfig())
    forces = (
        ("decided-spring-realistic", None),
        ("decided-grip-force-15-realistic", 15.0),
        ("decided-realistic-grip-force-35", 35.0),
    )
    for name, force in forces:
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
    assert decided.segmentation.geometric and decided.gripper.grip_force == 15.0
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


# Names first recorded after the grip study, so with no 35 N records to replay.
ADDED_SINCE_THE_GRIP_STUDY = {
    "decided-noslip-realistic",
    "decided-low-grasps-noslip-realistic",
    "decided-approach-stop-realistic",
    "decided-wide-calibration-realistic",
    "decided-wide-calibration-realistic-2x",
    "decided-wide-calibration-realistic-3x",
}


def test_every_name_the_grip_study_changed_has_a_35_newton_twin():
    # Records taken before the grip study held 35 N under these names, and must replay.
    for name, build in VARIANTS.items():
        config = build(StackConfig())
        held_the_decided_force = config.gripper.grip_force == 15.0 and "grip-force-15" not in name
        if not name.startswith("decided") or name.endswith("-grip-force-35") or not held_the_decided_force:
            continue
        if name in ADDED_SINCE_THE_GRIP_STUDY:
            continue

        twin = VARIANTS[f"{name}-grip-force-35"](StackConfig())

        assert twin == replace(config, gripper=replace(config.gripper, grip_force=35.0))


def test_the_stroke_padding_variant_changes_only_its_flag():
    decided = VARIANTS["decided-realistic"](StackConfig())
    changed = VARIANTS["decided-stroke-padding-realistic"](StackConfig())

    assert changed.grasp.padding_may_use_margin and not decided.grasp.padding_may_use_margin
    assert replace(changed, grasp=decided.grasp) == decided


def test_the_noslip_variants_change_only_the_contact_solver():
    for name in ("default", "decided", "decided-spring", "decided-grip-force-15", "decided-low-grasps"):
        base = VARIANTS[f"{name}-realistic"](StackConfig())
        noslip = VARIANTS[f"{name}-noslip-realistic"](StackConfig())

        assert base.physics.noslip_iterations == 0
        assert noslip.physics.noslip_iterations > 0
        assert replace(noslip, physics=base.physics) == base


def test_the_35_newton_noslip_variant_changes_only_the_force():
    noslip = VARIANTS["decided-noslip-realistic"](StackConfig())
    forced = VARIANTS["decided-grip-force-35-noslip-realistic"](StackConfig())

    assert forced.gripper.grip_force == 35.0
    assert replace(forced, gripper=noslip.gripper) == noslip


def test_the_approach_stop_variant_changes_only_its_flag():
    decided = VARIANTS["decided-realistic"](StackConfig())
    changed = VARIANTS["decided-approach-stop-realistic"](StackConfig())

    assert changed.approach.give_up_when_pressing and not decided.approach.give_up_when_pressing
    assert replace(changed, approach=decided.approach) == decided


def test_the_wide_calibration_variants_change_only_the_flag():
    for cell in ("", "-2x", "-3x"):
        decided = VARIANTS[f"decided-realistic{cell}"](StackConfig())
        wide = VARIANTS[f"decided-wide-calibration-realistic{cell}"](StackConfig())

        assert wide.camera.self_calibration_wide_limits and not decided.camera.self_calibration_wide_limits
        assert replace(wide, camera=decided.camera) == decided
        assert replace(wide.camera, self_calibration_wide_limits=False) == decided.camera
