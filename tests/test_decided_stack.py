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
