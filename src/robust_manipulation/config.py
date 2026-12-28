"""Every tunable number in one place, grouped by module.

Defaults follow docs/decisions.md. The switches that D1 to D3 ask evaluation
to ablate (unknown policy, D2's rules, the sampler, the pre-grasp share) live
here so a trial can flip them without touching code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace


@dataclass
class WorkspaceConfig:
    """The box the map covers (D2's cell model): the Panda's reach around its base."""

    box_min: tuple[float, float, float] = (-0.30, -0.80, -0.05)
    box_max: tuple[float, float, float] = (1.00, 0.80, 1.20)
    # The table, as a box: center and half sizes. Its top is at z = 0.
    table_center: tuple[float, float, float] = (0.55, 0.0, -0.02)
    table_half_size: tuple[float, float, float] = (0.40, 0.60, 0.02)
    # The arm starts each trial here, upright and above the camera's view, so that
    # its own shadow does not cover the table. D2 blocks unknown space, and
    # Menagerie's home pose holds the hand over the table, where its shadow cut off
    # every path down to the objects. Bin-picking cells park the arm the same way.
    arm_start_qpos: tuple[float, ...] = (0.0, -0.3, 0.0, -0.6, 0.0, 0.9, 0.785)

    @property
    def table_top(self) -> float:
        """The height the stack believes the table's surface is at."""
        return self.table_center[2] + self.table_half_size[2]


@dataclass
class CameraConfig:
    """A fixed depth camera looking at the table from the far side (D1, D2).

    This is the primary camera, and by default the only one (D4). `extra_views`
    mounts more fixed cameras with the same sensor to see into its shadows.
    """

    position: tuple[float, float, float] = (1.45, 0.0, 0.80)
    target: tuple[float, float, float] = (0.50, 0.0, 0.0)
    fovy_degrees: float = 58.0  # vertical field of view, close to a RealSense D435 depth stream
    width: int = 640
    height: int = 480
    min_range: float = 0.10
    max_range: float = 2.50
    # Axial noise: sigma = base + quadratic * (depth - reference)^2, a Kinect-style fit (D4).
    noise_base: float = 0.0012
    noise_quadratic: float = 0.0019
    noise_reference_depth: float = 0.40
    dropout_fraction: float = 0.01
    quantization: float = 0.002
    frames: int = 5  # D1: a fixed frame count, so the map's evidence is comparable across trials
    # Mixed pixels at depth edges: a share of pixels next to a depth jump take a value in between.
    edge_artifact_fraction: float = 0.3
    edge_jump: float = 0.03  # meters of depth change that count as an edge
    # The driver's flying-pixel filter drops pixels whose depth jumps more than this
    # from a neighbor; 0 turns it off. Neighbors on the table differ by a few
    # millimeters even at grazing angles, mixed pixels by several centimeters.
    flying_pixel_jump: float = 0.02
    # Camera pose error drawn once per trial (D4 red team): the largest real error for a fixed camera.
    extrinsic_position_sigma: float = 0.005
    extrinsic_rotation_sigma_degrees: float = 0.5
    # Correct each camera's pose against the table top and the robot's own body.
    self_calibrate: bool = False
    # With self_calibrate: also weigh how large calibration error is (the two extrinsic
    # sigmas above), so that a robot model or table that is slightly off cannot drag
    # the camera in directions the cell barely measures.
    self_calibration_prior: bool = False
    # With self_calibrate: accept larger corrections (self_calibration.WIDE_LIMITS), for
    # a camera that is further off than the limits for calibration error allow.
    self_calibration_wide_limits: bool = False
    # For that fit: how far the table and the robot model may be from the real ones.
    self_calibration_surface_sigma: float = 0.001  # meters
    # With self_calibrate: find the table's points in the cloud (the plane near the believed
    # height), instead of taking them from the simulator's labels.
    table_from_geometry: bool = False
    # D2's robot filter from the joint readings and the robot model, as a real system
    # does it. Off, the simulator's segmentation image says which pixels are the robot.
    joint_state_filter: bool = False
    # Points this close to the model's hulls count as robot. It has to cover the
    # camera's pose error, which is far larger than the depth noise or encoder error
    # (docs/decisions.md, "The robot filter from the joint state").
    joint_state_filter_margin: float = 0.05
    # One (position, target) pair per additional fixed camera.
    extra_views: tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...] = ()

    def views(self) -> list[CameraConfig]:
        """One single-camera config per camera, the primary first."""
        poses = [(self.position, self.target), *self.extra_views]
        return [replace(self, position=position, target=target, extra_views=()) for position, target in poses]


@dataclass
class SegmentationConfig:
    """How each camera's points are split into the target and everything else."""

    # Off, the simulator's labels say which points are the target. On, the pipeline
    # finds them from geometry, as a real system does (segment_target): it drops the
    # table, clusters the rest and takes the cluster nearest a hint.
    geometric: bool = False
    # For geometric: a real cell is told roughly where the target is, by a click or a
    # detector's box. The hint is the target's true center of mass moved this many
    # meters in a random horizontal direction. 2 cm is a judgment call.
    hint_offset: float = 0.02
    # For geometric: fit the table's plane to each camera's points, instead of
    # dropping what lies near the believed height. The camera's calibration error
    # moves the table it sees by more than the clearance, as a real one's does.
    fit_table_plane: bool = False


@dataclass
class MapConfig:
    """OctoMap parameters (its defaults) and the D1 and D2 switches."""

    resolution: float = 0.01
    prob_hit: float = 0.7
    prob_miss: float = 0.4
    clamp_min: float = 0.1192
    clamp_max: float = 0.971
    occupancy_threshold: float = 0.5  # D1 v1
    unknown_policy: str = "occupied"  # D2: "occupied" or "free"
    robot_filter: bool = True  # D2 rule: free the robot's padded body at the start state
    cell_model: bool = True  # D2 rule: static cell model, out-of-view space free
    grasp_exception: bool = True  # D2 exception: fingers may enter the target's shadow
    # A loosening of D2 under evaluation: during approach, closing and lift the fingers
    # (not the hand or arm) may enter any unknown voxel. Part of the grasp exception,
    # so it does nothing with that switched off.
    fingers_enter_unknown: bool = False
    link_padding: float = 0.01  # D1: meters added to every collision sphere
    # During approach, closing and lift, check the fingers against the table's plane with
    # their true shape, instead of with their padded spheres against the table's voxels.
    # The spheres reach 6 mm past the real fingertips, and padding and voxel size add
    # about 2 cm more, so no grasp of a thin object lying flat passes (grasps of one sit
    # at 1 to 2 cm, and the spheres need 3.4 cm). Everything that stands higher than one
    # voxel above the table still blocks the spheres.
    fingers_to_table_plane: bool = False
    # Meters the true finger shape keeps above the table. It covers the simulated cell's
    # table height error (up to 3 mm), tilt and encoder error (about 1 mm each). The
    # fingertips are 9 mm below the grasp point, so it lets grasps down to 14 mm.
    finger_table_clearance: float = 0.005


@dataclass
class PlannerConfig:
    """The joint-space PRM and its samplers (D3). Every sampler uses the same node-check policy."""

    sampler: str = "uniform"  # "uniform", "cell" or "halton"
    num_samples: int = 2000
    k_neighbors: int = 12
    # A fallback batch, as a share of num_samples, drawn near a query's start and goal (the
    # pre-grasp and post-lift ends) when the roadmap has no route between them (D3). 0 turns it off.
    end_bias_share: float = 0.25
    end_bias_sigma: float = 0.15  # radians
    edge_step: float = 0.03  # radians, largest joint change between collision checks on an edge
    cell_retries: int = 5  # draws per cell; the sampler logs each cell's free fraction
    # Budgets count collision checks, not seconds, so results do not depend on machine load.
    max_collision_checks: int = 200_000  # per query
    time_budget: float = 60.0  # seconds per query, a safety stop only
    seed: int = 0


@dataclass
class GraspConfig:
    """PCA grasp candidates around the target's principal axes."""

    max_opening: float = 0.08  # Panda hand stroke
    finger_depth: float = 0.04  # distance from the TCP back to the palm along the approach
    downsample_voxel: float = 0.005  # even out point density before PCA (reframe, OBBTree)
    num_rolls: int = 4
    num_depths: int = 3
    num_approach_tilts: int = 3
    pregrasp_distance: float = 0.10
    # How grasps are proposed: "ranked" (sampled around the principal axes, best
    # first), or for evaluation "unranked" (the same candidates in random order)
    # or "centroid" (the naive single grasp).
    strategy: str = "ranked"
    # Propose and score grasps on the target's points completed by mirror symmetry
    # (grasping/shape_completion.py). The collision map does not change.
    symmetry_completion: bool = False
    # A grasp whose seen width fits with the fingers' spare room, but whose width
    # padded for the unseen side only fits without it, is offered after all others.
    # The guess about the unseen side then spends the spare room. Off by default.
    padding_may_use_margin: bool = False


@dataclass
class GripperConfig:
    """How hard the simulated hand holds what it closed on."""

    # Newtons each finger presses with once the hand has closed, at any opening above
    # 1 cm, as the Franka Hand does when it grasps. None keeps Menagerie's spring as the
    # scene scales it, whose force grows with the width: about 12 N per finger at 5 cm.
    grip_force: float | None = None

    def __post_init__(self):
        # Written so that nan fails too.
        if self.grip_force is not None and not 0 < self.grip_force < math.inf:
            raise ValueError(f"grip_force must be positive and finite, or None, not {self.grip_force}")


@dataclass
class PhysicsConfig:
    """How MuJoCo solves contacts. The defaults are those every recorded run used."""

    # Passes of MuJoCo's "noslip" solver after its main one; 0 turns it off. MuJoCo's
    # soft friction lets a loaded contact creep even inside the friction cone. A grip
    # on a curved side loads friction with a share of the grip force, so the object
    # creeps out of still fingers in seconds (GripperConfig.grip_force makes it
    # faster). The passes remove that creep; the friction cone still applies.
    noslip_iterations: int = 0

    def __post_init__(self):
        if self.noslip_iterations < 0:
            raise ValueError(f"noslip_iterations must not be negative, not {self.noslip_iterations}")


@dataclass
class ApproachConfig:
    """The hand's way down onto the grasp (guarded_approach.py)."""

    # Give a grasp up, and back out, when a finger presses harder than the hand is rated
    # for before the hand is down. Off, the hand goes on whatever force that takes.
    give_up_when_pressing: bool = False


@dataclass
class RegraspConfig:
    """Trying again after a grasp the gripper reports as failed. One attempt turns it off."""

    max_attempts: int = 1
    # Meters between the fingers at or below which they hold nothing: closed on air
    # they meet, and the thinnest wall in the object set (the mug's) is thicker.
    empty_width: float = 0.002
    # A new candidate this close to a failed one, in TCP position and in both the
    # approach and closing directions, is skipped: the calibration error is still
    # the same, so nearly the same grasp would fail the same way. The angle takes in
    # the generator's neighboring tilts and rolls, which step by 15 degrees.
    skip_distance: float = 0.02
    skip_angle_degrees: float = 20.0


@dataclass
class ImperfectionConfig:
    """For evaluation: ways a real cell differs from what the stack believes about it.

    Each is off at zero. A (low, high) pair bounds the size of an error whose sign
    or direction is random; the values are drawn once per trial and held.
    """

    # Radians each joint's encoder reads off the true angle.
    encoder_offset: tuple[float, float] = (0.0, 0.0)
    # How far the robot model that self-calibration and the joint-state filter hold
    # is from the robot the camera sees: each link hull is scaled about its center
    # and shifted.
    hull_scale_error: tuple[float, float] = (0.0, 0.0)  # share of the hull's size
    hull_offset: tuple[float, float] = (0.0, 0.0)  # meters
    # The true table against the believed one, whose top is at z = 0.
    table_height_error: tuple[float, float] = (0.0, 0.0)  # meters
    table_tilt_degrees: float = 0.0  # about a random horizontal line through its middle
    # Share of the true depth that every depth reading is long or short by.
    depth_scale_error: tuple[float, float] = (0.0, 0.0)
    # Multiplies the true camera pose error drawn from CameraConfig's extrinsic sigmas.
    # Those sigmas are also what the weighted self-calibration believes, so growing this
    # instead of them gives a cell worse than the stack thinks.
    extrinsic_error_scale: float = 1.0


@dataclass
class StackConfig:
    workspace: WorkspaceConfig = field(default_factory=WorkspaceConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    map: MapConfig = field(default_factory=MapConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    grasp: GraspConfig = field(default_factory=GraspConfig)
    gripper: GripperConfig = field(default_factory=GripperConfig)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    approach: ApproachConfig = field(default_factory=ApproachConfig)
    regrasp: RegraspConfig = field(default_factory=RegraspConfig)
    imperfections: ImperfectionConfig = field(default_factory=ImperfectionConfig)


def decided_stack(config: StackConfig | None = None) -> StackConfig:
    """The stack docs/decisions.md settles on ("The decided stack"), on top of `config`.

    StackConfig()'s own defaults stay those of the first evaluations, so that every
    recorded run replays. This turns on what the evidence favored: the weighted camera
    self-calibration, the robot filter from the joint state, the table and the target
    found from geometry instead of the simulator's labels, a held grip force of 15 N per
    finger, and D2 loosened so the fingers may enter unknown space. Every decided run
    recorded before the grip study held 35 N instead.
    """
    config = config or StackConfig()
    camera = replace(
        config.camera,
        self_calibrate=True,
        self_calibration_prior=True,
        joint_state_filter=True,
        table_from_geometry=True,
    )
    segmentation = replace(config.segmentation, geometric=True, fit_table_plane=True)
    gripper = replace(config.gripper, grip_force=15.0)
    map_config = replace(config.map, fingers_enter_unknown=True)
    return replace(
        config, camera=camera, segmentation=segmentation, gripper=gripper, map=map_config
    )
