"""Tabletop scenes in MuJoCo: the Panda, a table, a fixed depth camera and objects (D4).

Every object and the table collide through geoms in COLLISION_GROUP, the group
panda.xml uses for its own collision geoms. The camera renders only that group,
so sensing, ground truth and physics all see the same geometry.

An object's `xy` is the center of its footprint's bounding box, not the origin of
its mesh: YCB mesh origins sit up to 12 cm off center.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import mujoco
import numpy as np
import trimesh

from robust_manipulation import assets
from robust_manipulation.config import CameraConfig, StackConfig
from robust_manipulation.sim import hulls
from robust_manipulation.sim.imperfections import Imperfections, draw_imperfections

COLLISION_GROUP = 3  # panda.xml's "collision" default class
VISUAL_GROUP = 2
SITE_GROUP = 4  # hidden from every render

ARM_JOINT_NAMES = tuple(f"joint{i}" for i in range(1, 8))
FINGER_JOINT_NAMES = ("finger_joint1", "finger_joint2")
FINGER_BODY_NAMES = ("left_finger", "right_finger")
TCP_SITE_NAME = "tcp"
TCP_OFFSET = (0.0, 0.0, 0.1034)  # in the hand frame: midway between the fingertip pads
GRASP_WELD_NAME = "grasp_weld"

# Published YCB object masses in kg, all from Calli et al. 2015, IEEE Robotics & Automation
# Magazine 22(3), Table 2. Its arXiv preprint (1502.03143) and the 2017 IJRR Table 1 differ for
# some objects, and the preprint has no Rubik's cube.
YCB_MASSES = {
    "003_cracker_box": 0.411,
    "004_sugar_box": 0.514,
    "005_tomato_soup_can": 0.349,
    "006_mustard_bottle": 0.603,
    "010_potted_meat_can": 0.370,
    "021_bleach_cleanser": 1.131,
    "025_mug": 0.118,
    "061_foam_brick": 0.028,
    "009_gelatin_box": 0.097,
    "011_banana": 0.066,
    "013_apple": 0.068,
    "014_lemon": 0.029,
    "017_orange": 0.047,
    "040_large_marker": 0.0158,
    "056_tennis_ball": 0.058,
    "077_rubiks_cube": 0.094,
    "012_strawberry": 0.018,
    "016_pear": 0.049,
    "018_plum": 0.025,
    "030_fork": 0.034,
    "038_padlock": 0.304,
    "043_phillips_screwdriver": 0.097,
    "065-a_cups": 0.013,  # the smallest of the stacking cups
    "070-b_colored_wood_blocks": 0.0108,  # the table's one mass for the colored wood blocks
}
PRIMITIVE_DENSITY = 300.0  # kg/m^3, light packaging

# Objects with a horizontal width under the hand's 8 cm stroke that are short enough to
# grasp from above. The mug is left out: only its rim or handle fits between the fingers.
TARGET_CANDIDATES = (
    "004_sugar_box",
    "005_tomato_soup_can",
    "006_mustard_bottle",
    "010_potted_meat_can",
    "061_foam_brick",
)
# Targets may come from any of these sets. The stack was diagnosed and tuned on the
# development targets. The held-out ones have since served diagnosis and the choice of grip
# force. The confirmation ones are still unseen and stay so until the final run.
TARGET_SETS = {
    "development": TARGET_CANDIDATES,
    "held-out": assets.HELD_OUT_YCB_OBJECTS,
    "confirmation": assets.CONFIRMATION_YCB_OBJECTS,
}
OCCLUDER_CANDIDATES = ("003_cracker_box", "021_bleach_cleanser")
HIDDEN_CANDIDATES = ("005_tomato_soup_can", "010_potted_meat_can", "061_foam_brick")

_SETTLE_SECONDS = 0.6
_DROP_HEIGHT = 0.0005  # objects start just above the table, so settling never starts in penetration
# Menagerie's finger actuator squeezes a 4 cm object with about 1 N per finger, so the sugar box
# (514 g) slips out of a friction grasp. Scaled up, each finger presses 250 N per meter of
# opening, about 14 N on a 5.5 cm object: just under the real hand's 30 to 70 N if that counts
# both fingers (docs/decisions.md, "Why the mustard bottle's grasps fail";
# GripperConfig.grip_force).
_GRIP_STRENGTH_SCALE = 10.0
_FINGER_FRICTION = (1.5, 0.02, 0.0001)
_OBJECT_FRICTION = (1.0, 0.02, 0.0001)


@dataclass
class ObjectPlacement:
    """One object standing on the table."""

    name: str  # a YCB name for kind "ycb", otherwise any unique name
    kind: str  # "ycb", "box" or "cylinder"
    xy: tuple[float, float]  # footprint center on the table
    yaw: float = 0.0
    # box: full extents (x, y, z). cylinder: (radius, height). ycb: unused.
    size: tuple[float, ...] | None = None


@dataclass
class SceneSpec:
    placements: list[ObjectPlacement]
    target: str  # name of the object to grasp


@dataclass
class Scene:
    """A compiled scene, settled and ready to sense and act in."""

    model: mujoco.MjModel
    data: mujoco.MjData
    spec: SceneSpec
    config: StackConfig
    body_ids: dict[str, int]  # object name -> body id
    target_body_id: int
    robot_body_ids: frozenset[int]
    camera_id: int
    # State after settling, so a trial can return to it.
    initial_qpos: np.ndarray = field(repr=False, default=None)
    initial_ctrl: np.ndarray = field(repr=False, default=None)
    imperfections: Imperfections = field(default_factory=Imperfections)

    @property
    def arm_qpos_addresses(self) -> np.ndarray:
        return np.array([self.model.joint(n).qposadr[0] for n in ARM_JOINT_NAMES])

    @property
    def arm_qpos(self) -> np.ndarray:
        return self.data.qpos[self.arm_qpos_addresses].copy()

    @property
    def reported_arm_qpos(self) -> np.ndarray:
        """What the joint encoders read, which is all the stack knows of the arm."""
        return self.arm_qpos + self.imperfections.encoder_offset

    def reset(self) -> None:
        """Put the robot and every object back to the settled start state."""
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.initial_qpos
        self.data.ctrl[:] = self.initial_ctrl
        mujoco.mj_forward(self.model, self.data)


def camera_pose(camera: CameraConfig) -> tuple[np.ndarray, np.ndarray]:
    """Position and world-from-camera rotation; the camera looks along its -z, image up is +y."""
    position = np.array(camera.position, dtype=float)
    back = position - np.array(camera.target, dtype=float)
    back /= np.linalg.norm(back)
    right = np.cross([0.0, 0.0, 1.0], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    return position, np.column_stack([right, up, back])


def camera_name(view: int) -> str:
    """The MuJoCo name of a view's camera; view 0 is the primary one."""
    return "depth" if view == 0 else f"depth_{view}"


def _yaw_rotation(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@lru_cache(maxsize=None)
def _hull_mesh(path: str) -> tuple[np.ndarray, float]:
    """Hull vertices and hull volume of a mesh file, loaded once per process."""
    hull = trimesh.load(path, force="mesh").convex_hull
    return np.array(hull.vertices), float(hull.volume)


def _collision_mesh_paths(name: str) -> list[str]:
    parts = assets.ycb_convex_parts(name)
    return [str(p) for p in parts] if parts else [str(assets.ycb_mesh(name))]


def _local_vertices(placement: ObjectPlacement) -> np.ndarray:
    """Points spanning the object's collision geometry in its body frame."""
    if placement.kind == "ycb":
        return np.vstack([_hull_mesh(p)[0] for p in _collision_mesh_paths(placement.name)])
    if placement.kind == "box":
        half = np.array(placement.size) / 2
        return np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half
    if placement.kind == "cylinder":
        radius, height = placement.size
        angles = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        ring = np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])
        return np.vstack(
            [np.column_stack([ring, np.full(len(ring), z)]) for z in (-height / 2, height / 2)]
        )
    raise ValueError(f"unknown object kind: {placement.kind}")


def _body_pose(placement: ObjectPlacement) -> tuple[np.ndarray, np.ndarray]:
    """Body position and rotation that stand the object on the table at its footprint center."""
    rotation = _yaw_rotation(placement.yaw)
    rotated = _local_vertices(placement) @ rotation.T
    low, high = rotated.min(axis=0), rotated.max(axis=0)
    center = (low + high) / 2
    position = np.array(
        [placement.xy[0] - center[0], placement.xy[1] - center[1], -low[2] + _DROP_HEIGHT]
    )
    return position, rotation


def world_vertices(placement: ObjectPlacement) -> np.ndarray:
    """Vertices of the object as placed, before physics settles it."""
    position, rotation = _body_pose(placement)
    return _local_vertices(placement) @ rotation.T + position


def _place_on_true_table(
    config: StackConfig, imperfections: Imperfections, position: np.ndarray, rotation: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """A pose given relative to the believed table, carried along to where the table really is."""
    middle = np.array([*config.workspace.table_center[:2], 0.0])
    tilt = imperfections.table_rotation
    moved = tilt @ (position - middle) + middle + [0.0, 0.0, imperfections.table_height]
    return moved, tilt @ rotation


def _quat_of(rotation: np.ndarray) -> np.ndarray:
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rotation.flatten())
    return quat


def _add_table(spec: mujoco.MjSpec, config: StackConfig, imperfections: Imperfections) -> None:
    position, rotation = np.array(config.workspace.table_center), np.eye(3)
    if imperfections.table_is_off:
        position, rotation = _place_on_true_table(config, imperfections, position, rotation)
    spec.worldbody.add_geom(
        name="table",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=position,
        quat=_quat_of(rotation),
        size=config.workspace.table_half_size,
        group=COLLISION_GROUP,
        friction=_OBJECT_FRICTION,
        rgba=(0.6, 0.5, 0.4, 1.0),
    )
    spec.worldbody.add_light(pos=(0.5, 0.0, 2.0), dir=(0.0, 0.0, -1.0))


def _add_camera(spec: mujoco.MjSpec, camera: CameraConfig, name: str) -> None:
    position, rotation = camera_pose(camera)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rotation.flatten())
    spec.worldbody.add_camera(name=name, pos=position, quat=quat, fovy=camera.fovy_degrees)
    spec.visual.global_.offwidth = max(camera.width, spec.visual.global_.offwidth)
    spec.visual.global_.offheight = max(camera.height, spec.visual.global_.offheight)
    # Clip planes are multiples of the model extent; fix it so they do not move with the objects.
    spec.stat.extent = 2.0
    spec.visual.map.znear = 0.02
    spec.visual.map.zfar = 10.0


def _prepare_robot(spec: mujoco.MjSpec) -> None:
    spec.body("hand").add_site(name=TCP_SITE_NAME, pos=TCP_OFFSET, group=SITE_GROUP)
    for body in spec.bodies:
        if body.name != "world":
            # The real Panda compensates gravity; without this the position servos sag.
            body.gravcomp = 1.0
    for name in FINGER_BODY_NAMES:
        for geom in spec.body(name).geoms:
            geom.condim = 4
            geom.friction = _FINGER_FRICTION
    gripper = spec.actuator("actuator8")
    gripper.gainprm[0] *= _GRIP_STRENGTH_SCALE
    gripper.biasprm[1] *= _GRIP_STRENGTH_SCALE
    gripper.biasprm[2] *= _GRIP_STRENGTH_SCALE


def _add_object(spec: mujoco.MjSpec, placement: ObjectPlacement) -> None:
    position, rotation = _body_pose(placement)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rotation.flatten())
    body = spec.worldbody.add_body(name=placement.name, pos=position, quat=quat)
    body.add_freejoint()
    collision = dict(group=COLLISION_GROUP, condim=4, friction=_OBJECT_FRICTION)
    if placement.kind == "ycb":
        _add_ycb_geoms(spec, body, placement.name, collision)
    elif placement.kind == "box":
        half = np.array(placement.size) / 2
        mass = PRIMITIVE_DENSITY * float(np.prod(placement.size))
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=half, mass=mass, **collision)
    else:
        radius, height = placement.size
        mass = PRIMITIVE_DENSITY * np.pi * radius**2 * height
        size = (radius, height / 2, 0.0)
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=size, mass=mass, **collision)


def _add_ycb_geoms(spec, body, name: str, collision: dict) -> None:
    visual_mesh = f"{name}_visual"
    spec.add_mesh(name=visual_mesh, file=str(assets.ycb_mesh(name)))
    body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=visual_mesh,
        group=VISUAL_GROUP,
        contype=0,
        conaffinity=0,
        mass=0.0,
    )
    paths = _collision_mesh_paths(name)
    volumes = np.array([_hull_mesh(p)[1] for p in paths])
    masses = YCB_MASSES[name] * volumes / volumes.sum()
    for index, (path, mass) in enumerate(zip(paths, masses)):
        mesh_name = f"{name}_collision_{index}"
        spec.add_mesh(name=mesh_name, file=path)
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh_name, mass=mass, **collision)


def _add_grasp_weld(spec: mujoco.MjSpec, target: str) -> None:
    """An inactive weld the executor may switch on in planner-only runs."""
    spec.add_equality(
        name=GRASP_WELD_NAME,
        type=mujoco.mjtEq.mjEQ_WELD,
        objtype=mujoco.mjtObj.mjOBJ_BODY,
        name1="hand",
        name2=target,
        active=False,
    )


def _robot_body_ids(model: mujoco.MjModel) -> frozenset[int]:
    root = model.body("link0").id
    return frozenset(i for i in range(model.nbody) if model.body_rootid[i] == model.body_rootid[root])


def robot_hull_geoms(model: mujoco.MjModel, robot_body_ids: frozenset[int]) -> list[int]:
    """The robot's collision geoms, whose hulls are what a camera renders of it (D4)."""
    return [
        g
        for g in range(model.ngeom)
        if model.geom_bodyid[g] in robot_body_ids and model.geom_group[g] == COLLISION_GROUP
    ]


def _settle(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    for _ in range(int(_SETTLE_SECONDS / model.opt.timestep)):
        mujoco.mj_step(model, data)
    data.qvel[:] = 0.0
    data.qacc_warmstart[:] = 0.0
    data.time = 0.0
    mujoco.mj_forward(model, data)


def _park_arm(model: mujoco.MjModel, data: mujoco.MjData, arm_qpos) -> None:
    """Put the arm at arm_qpos and aim its position servos there, so it stays."""
    # Menagerie names joint i's servo "actuator<i>".
    for number, (name, value) in enumerate(zip(ARM_JOINT_NAMES, arm_qpos), start=1):
        data.qpos[model.joint(name).qposadr[0]] = value
        data.ctrl[model.actuator(f"actuator{number}").id] = value


def build_scene(spec: SceneSpec, config: StackConfig, rng: np.random.Generator | None = None) -> Scene:
    """Compile the scene, park the arm at its start pose and let the objects settle.

    With `rng`, the configured imperfections are drawn from it; without, the cell is perfect.
    """
    names = [p.name for p in spec.placements]
    if len(set(names)) != len(names):
        raise ValueError(f"object names must be unique: {names}")
    if spec.target not in names:
        raise ValueError(f"target {spec.target} is not in the scene")

    mjspec = mujoco.MjSpec.from_file(str(assets.panda_xml()))
    mjspec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    mjspec.option.impratio = 10.0
    mjspec.option.noslip_iterations = config.physics.noslip_iterations
    _prepare_robot(mjspec)
    imperfections = Imperfections()
    if rng is not None:
        imperfections = draw_imperfections(rng, config.imperfections, len(config.camera.views()))
    _add_table(mjspec, config, imperfections)
    for index, view in enumerate(config.camera.views()):
        _add_camera(mjspec, view, camera_name(index))
    for placement in spec.placements:
        _add_object(mjspec, placement)
    _add_grasp_weld(mjspec, spec.target)
    model = mjspec.compile()
    data = mujoco.MjData(model)

    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    _park_arm(model, data, config.workspace.arm_start_qpos)
    # The home keyframe predates the objects, so their poses come from the placements.
    for placement in spec.placements:
        address = model.body(placement.name).jntadr[0]
        start = model.jnt_qposadr[address]
        position, rotation = _body_pose(placement)
        if imperfections.table_is_off:
            position, rotation = _place_on_true_table(config, imperfections, position, rotation)
        data.qpos[start : start + 7] = np.concatenate([position, _quat_of(rotation)])
    _settle(model, data)

    body_ids = {name: model.body(name).id for name in names}
    return Scene(
        model=model,
        data=data,
        spec=spec,
        config=config,
        body_ids=body_ids,
        target_body_id=body_ids[spec.target],
        robot_body_ids=_robot_body_ids(model),
        camera_id=model.camera(camera_name(0)).id,
        initial_qpos=data.qpos.copy(),
        initial_ctrl=data.ctrl.copy(),
        imperfections=imperfections,
    )


# Random scenes

_REACH_X = (0.35, 0.72)
_REACH_Y = (-0.32, 0.32)
_GAP = 0.02  # free space between footprints
_MIN_VISIBLE_SHARE = 0.5  # of the target's surface points
_MAX_ATTEMPTS = 200

# The narrow reach (D3): the target in a slot between two tall walls. Across the slot the hand
# with its collision spheres and padding needs about 11 cm, so the gap leaves a few centimeters.
_SLOT_TARGETS = ("010_potted_meat_can", "061_foam_brick")  # low, with one narrow side
_SLOT_GAP = (0.14, 0.17)  # between the walls' inner faces
_SLOT_WALL_LENGTH = (0.12, 0.16)  # along the slot
_SLOT_WALL_THICKNESS = 0.04
_SLOT_WALL_HEIGHT = (0.16, 0.20)  # over twice the target, so the fingers reach down between them
_SLOT_X = (0.45, 0.60)
_SLOT_Y = (-0.15, 0.15)
_SLOT_MAX_TURN = 0.3  # radians away from the camera's line of sight

# The post (D3): the target on the robot's left and a tall post on its drop-off side, so
# the straight joint-space motion to and from it sweeps into the post. The bearings and
# distances are polar coordinates about the robot's base, which is how joint 1 swings the arm.
_POST_TARGET_X = (0.45, 0.60)
_POST_TARGET_Y = (0.08, 0.25)
_POST_BEARING_STEP = (0.30, 0.50)  # radians from the target toward the drop-off side
_POST_DISTANCE = (0.45, 0.55)  # from the base, where the forearm and hand pass
_POST_RADIUS = 0.03
_POST_HEIGHT = (0.40, 0.50)  # higher than the lifted hand, and still inside the camera's view


def footprint_radius(placement: ObjectPlacement) -> float:
    vertices = world_vertices(placement)
    return float(np.linalg.norm(vertices[:, :2] - placement.xy, axis=1).max())


def visible_share(
    placement: ObjectPlacement, others: list[ObjectPlacement], camera: CameraConfig
) -> float:
    """Share of the object's vertices with a clear line to the camera past the other objects."""
    vertices = world_vertices(placement)[::4]
    blocked = np.zeros(len(vertices), dtype=bool)
    origin = np.array(camera.position, dtype=float)
    for other in others:
        planes = hulls.halfspaces(world_vertices(other))
        blocked |= hulls.segments_blocked(origin, vertices, planes)
    return float(1.0 - blocked.mean())


def _overlaps(candidate: ObjectPlacement, placed: list[ObjectPlacement]) -> bool:
    radius = footprint_radius(candidate)
    return any(
        np.linalg.norm(np.subtract(candidate.xy, other.xy))
        < radius + footprint_radius(other) + _GAP
        for other in placed
    )


def _within_reach(xy: tuple[float, float]) -> bool:
    return _REACH_X[0] <= xy[0] <= _REACH_X[1] and _REACH_Y[0] <= xy[1] <= _REACH_Y[1]


def _random_xy(rng: np.random.Generator) -> tuple[float, float]:
    return (float(rng.uniform(*_REACH_X)), float(rng.uniform(*_REACH_Y)))


def _random_primitive(rng: np.random.Generator, index: int) -> ObjectPlacement:
    if rng.random() < 0.5:
        size = (rng.uniform(0.04, 0.08), rng.uniform(0.04, 0.10), rng.uniform(0.05, 0.20))
        kind = "box"
    else:
        size = (rng.uniform(0.02, 0.04), rng.uniform(0.05, 0.20))
        kind = "cylinder"
    return ObjectPlacement(
        name=f"{kind}_{index}",
        kind=kind,
        xy=(0.0, 0.0),
        yaw=float(rng.uniform(-np.pi, np.pi)),
        size=tuple(float(s) for s in size),
    )


def _hidden_pair(
    rng: np.random.Generator, camera: CameraConfig
) -> tuple[ObjectPlacement, ObjectPlacement]:
    """An occluder and a smaller object fully behind it as seen from the camera (D2)."""
    for _ in range(_MAX_ATTEMPTS):
        hidden = ObjectPlacement(
            name=str(rng.choice(HIDDEN_CANDIDATES)),
            kind="ycb",
            xy=(float(rng.uniform(0.38, 0.50)), float(rng.uniform(-0.22, 0.22))),
            yaw=float(rng.uniform(-np.pi, np.pi)),
        )
        # Put the occluder on the ground line from the hidden object toward the camera.
        occluder_x = hidden.xy[0] + float(rng.uniform(0.14, 0.19))
        toward_camera = np.subtract(camera.position[:2], hidden.xy)
        fraction = (occluder_x - hidden.xy[0]) / toward_camera[0]
        occluder_y = hidden.xy[1] + fraction * toward_camera[1]
        occluder = ObjectPlacement(
            name=str(rng.choice(OCCLUDER_CANDIDATES)),
            kind="ycb",
            xy=(occluder_x, float(occluder_y)),
            yaw=float(rng.uniform(-0.2, 0.2)),  # broad side toward the camera
        )
        if not _overlaps(hidden, [occluder]) and visible_share(hidden, [occluder], camera) == 0.0:
            return occluder, hidden
    raise RuntimeError("could not place a hidden object; check the camera pose")


def _beside(
    anchor: ObjectPlacement, placement: ObjectPlacement, rng: np.random.Generator, camera: CameraConfig
) -> tuple[float, float]:
    """A spot for `placement` next to `anchor`, across the camera's line of sight.

    The bounding circles of the two footprints end up 2 to 4 cm apart, which
    leaves 2 to 6 cm between the objects themselves: a finger reaching into that
    gap, which the camera cannot see, would hit the anchor.
    """
    toward_camera = np.subtract(camera.position[:2], anchor.xy)
    across = np.array([-toward_camera[1], toward_camera[0]]) / np.linalg.norm(toward_camera)
    side = rng.choice([-1.0, 1.0])
    distance = footprint_radius(anchor) + footprint_radius(placement) + _GAP + rng.uniform(0.0, 0.02)
    return tuple(float(v) for v in np.add(anchor.xy, side * distance * across))


def _try_sample(
    rng: np.random.Generator,
    camera: CameraConfig,
    targets: tuple[str, ...],
    hidden_obstacle: bool,
    target_beside_hidden: bool,
) -> SceneSpec | None:
    placed = list(_hidden_pair(rng, camera)) if hidden_obstacle else []
    total = int(rng.integers(3, 7))

    def place(candidate: ObjectPlacement) -> bool:
        for _ in range(_MAX_ATTEMPTS):
            candidate.xy = _random_xy(rng)
            if not _overlaps(candidate, placed):
                placed.append(candidate)
                return True
        return False

    # The target goes in first among the free objects, while there is room for it.
    used = {p.name for p in placed}
    target_name = str(rng.choice([n for n in targets if n not in used]))
    target = ObjectPlacement(target_name, "ycb", (0.0, 0.0), float(rng.uniform(-np.pi, np.pi)))
    if target_beside_hidden:
        hidden = placed[1]
        target.xy = _beside(hidden, target, rng, camera)
        if _overlaps(target, [placed[0]]) or not _within_reach(target.xy):
            return None
        placed.append(target)
    elif not place(target):
        return None

    used.add(target_name)
    others = [n for n in assets.YCB_OBJECTS if n not in used]
    extra = max(total - len(placed), 0)
    for name in rng.choice(others, size=min(extra, len(others)), replace=False):
        place(ObjectPlacement(str(name), "ycb", (0.0, 0.0), float(rng.uniform(-np.pi, np.pi))))
    for index in range(int(rng.integers(0, 3))):
        place(_random_primitive(rng, index))

    obstacles = [p for p in placed if p is not target]
    if visible_share(target, obstacles, camera) < _MIN_VISIBLE_SHARE:
        return None
    return SceneSpec(placements=placed, target=target_name)


def _narrowest_yaw(name: str, slot_yaw: float) -> float:
    """The yaw that turns the object's narrow side along the slot.

    The hand is long along the line the fingers close on, so between two walls it
    only fits when the fingers close along the slot.
    """

    def length_along_slot(yaw: float) -> float:
        vertices = world_vertices(ObjectPlacement(name, "ycb", (0.0, 0.0), yaw))
        return float(np.ptp(vertices[:, :2] @ [np.cos(slot_yaw), np.sin(slot_yaw)]))

    return float(min(np.linspace(-np.pi, np.pi, 72, endpoint=False), key=length_along_slot))


def _try_sample_narrow_reach(rng: np.random.Generator, camera: CameraConfig) -> SceneSpec | None:
    center = np.array([rng.uniform(*_SLOT_X), rng.uniform(*_SLOT_Y)])
    # The slot opens toward the camera, which can therefore see down into it.
    toward_camera = np.subtract(camera.position[:2], center)
    slot_yaw = float(np.arctan2(toward_camera[1], toward_camera[0]))
    slot_yaw += float(rng.uniform(-_SLOT_MAX_TURN, _SLOT_MAX_TURN))
    across = np.array([-np.sin(slot_yaw), np.cos(slot_yaw)])

    name = str(rng.choice(_SLOT_TARGETS))
    target = ObjectPlacement(name, "ycb", tuple(center.tolist()), _narrowest_yaw(name, slot_yaw))

    offset = (rng.uniform(*_SLOT_GAP) + _SLOT_WALL_THICKNESS) / 2
    walls = [
        ObjectPlacement(
            name=f"wall_{index}",
            kind="box",
            xy=tuple((center + side * offset * across).tolist()),
            yaw=slot_yaw,
            size=(
                float(rng.uniform(*_SLOT_WALL_LENGTH)),
                _SLOT_WALL_THICKNESS,
                float(rng.uniform(*_SLOT_WALL_HEIGHT)),
            ),
        )
        for index, side in enumerate((-1.0, 1.0))
    ]
    if visible_share(target, walls, camera) < _MIN_VISIBLE_SHARE:
        return None
    return SceneSpec(placements=[target, *walls], target=name)


def _try_sample_post(
    rng: np.random.Generator, camera: CameraConfig, targets: tuple[str, ...]
) -> SceneSpec | None:
    name = str(rng.choice(targets))
    xy = (float(rng.uniform(*_POST_TARGET_X)), float(rng.uniform(*_POST_TARGET_Y)))
    target = ObjectPlacement(name, "ycb", xy, float(rng.uniform(-np.pi, np.pi)))

    bearing = float(np.arctan2(xy[1], xy[0]) - rng.uniform(*_POST_BEARING_STEP))
    distance = float(rng.uniform(*_POST_DISTANCE))
    post = ObjectPlacement(
        name="post",
        kind="cylinder",
        xy=(distance * float(np.cos(bearing)), distance * float(np.sin(bearing))),
        size=(_POST_RADIUS, float(rng.uniform(*_POST_HEIGHT))),
    )
    if _overlaps(target, [post]) or visible_share(target, [post], camera) < _MIN_VISIBLE_SHARE:
        return None
    return SceneSpec(placements=[target, post], target=name)


def sample_scene_spec(
    rng: np.random.Generator,
    config: StackConfig,
    hidden_obstacle: bool = True,
    target_beside_hidden: bool = False,
    narrow_reach: bool = False,
    blocking_post: bool = False,
    object_set: str = "development",
) -> SceneSpec:
    """A random reachable tabletop scene with a visible, graspable target.

    Holds 3 to 6 YCB objects plus up to two primitives. With `hidden_obstacle`,
    the first two placements are an occluder and an object it hides from the camera.
    With `target_beside_hidden` as well, the target stands next to the hidden
    object, so a grasp that treats the unseen gap as free can hit it (D2).

    `narrow_reach` makes a different scene: only the target, in a slot between two
    tall walls (D3). `blocking_post` makes another: only the target and a tall post
    that the arm has to get around (D3). Both take `hidden_obstacle=False`.

    `object_set` names the set in TARGET_SETS the target is drawn from. Only the target
    changes: hidden objects, occluders and distractors stay the development ones. A narrow
    reach exists for the development set only, since its slot fits two particular targets.
    """
    if target_beside_hidden and not hidden_obstacle:
        raise ValueError("target_beside_hidden needs a hidden obstacle")
    if narrow_reach and hidden_obstacle:
        raise ValueError("a narrow reach has no hidden obstacle")
    if blocking_post and hidden_obstacle:
        raise ValueError("a blocking post has no hidden obstacle")
    if blocking_post and narrow_reach:
        raise ValueError("a scene is a narrow reach or a blocking post, not both")
    if narrow_reach and object_set != "development":
        raise ValueError("a narrow reach uses its own targets, not an object set's")
    targets = TARGET_SETS[object_set]
    for _ in range(_MAX_ATTEMPTS):
        if narrow_reach:
            spec = _try_sample_narrow_reach(rng, config.camera)
        elif blocking_post:
            spec = _try_sample_post(rng, config.camera, targets)
        else:
            spec = _try_sample(rng, config.camera, targets, hidden_obstacle, target_beside_hidden)
        if spec is not None:
            return spec
    raise RuntimeError("could not sample a scene")
