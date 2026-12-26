from robust_manipulation.config import StackConfig, decided_stack
from robust_manipulation.evaluation.run import VARIANTS


def test_the_decided_stack_with_imperfections_is_the_measured_no_labels_stack():
    # decisions.md measures the decided stack's parts as the no-labels variants.
    decided = VARIANTS["decided-realistic"](StackConfig())
    measured = VARIANTS["no-labels-grip-force-35-realistic"](StackConfig())

    assert decided == measured


def test_the_decided_stack_leaves_the_defaults_and_the_cell_alone():
    default = StackConfig()
    decided = decided_stack()

    assert StackConfig() == default  # building it changed nothing shared
    assert decided.imperfections == default.imperfections
    assert decided.map == default.map and decided.planner == default.planner
    assert decided.camera.self_calibrate and decided.camera.table_from_geometry
    assert decided.segmentation.geometric and decided.gripper.grip_force == 35.0


def test_the_fingers_in_unknown_candidate_changes_only_that_rule():
    decided = VARIANTS["decided-realistic"](StackConfig())
    loosened = VARIANTS["decided-fingers-in-unknown-realistic"](StackConfig())

    assert loosened.map.fingers_enter_unknown and not decided.map.fingers_enter_unknown
    assert loosened.camera == decided.camera and loosened.gripper == decided.gripper
