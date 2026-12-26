"""The fixed depth camera: render, add sensor noise, back-project, remove the robot (D2, D4).

Pixel convention: row 0 is the top of the image, pixel (u, v) has its center at
integer coordinates, so a point in the camera frame is
x = (u - cx) / fx * d, y = -(v - cy) / fy * d, z = -d (OpenGL, looking along -z).
`depth` is measured along the optical axis, not along the ray.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from robust_manipulation.config import CameraConfig
from robust_manipulation.data import CameraIntrinsics, SensorFrame
from robust_manipulation.sim.scene import COLLISION_GROUP, Scene, camera_name

_NEIGHBOR_SHIFTS = ((1, 0), (-1, 0), (1, 1), (-1, 1))  # (shift, axis)


@dataclass(frozen=True)
class ExtrinsicError:
    """How far the believed camera pose is from the true one, held for a whole trial."""

    translation: np.ndarray  # (3,) added to the true position, world frame
    rotation: np.ndarray  # (3, 3) applied to the true orientation about the camera center


def no_extrinsic_error() -> ExtrinsicError:
    return ExtrinsicError(np.zeros(3), np.eye(3))


def draw_extrinsic_error(
    rng: np.random.Generator, config: CameraConfig, scale: float = 1.0
) -> ExtrinsicError:
    """Draw a calibration error; call once per trial. Sigmas are per axis.

    `scale` multiplies the error after it is drawn (ImperfectionConfig.extrinsic_error_scale),
    so the same seed gives the same direction of error at every size.
    """
    translation = scale * rng.normal(0.0, config.extrinsic_position_sigma, 3)
    sigma = np.radians(config.extrinsic_rotation_sigma_degrees)
    rotation = Rotation.from_rotvec(scale * rng.normal(0.0, sigma, 3)).as_matrix()
    return ExtrinsicError(translation, rotation)


def camera_intrinsics(config: CameraConfig) -> CameraIntrinsics:
    focal = config.height / 2 / np.tan(np.radians(config.fovy_degrees) / 2)
    return CameraIntrinsics(
        width=config.width,
        height=config.height,
        fx=float(focal),
        fy=float(focal),
        cx=(config.width - 1) / 2,
        cy=(config.height - 1) / 2,
    )


def _largest_neighbor_jump(depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per pixel, the largest depth change to a 4-neighbor and that neighbor's depth.

    Pixels with no return (depth 0) on either side do not count as a jump.
    """
    other_side = depth.copy()
    largest_jump = np.zeros_like(depth)
    for shift, axis in _NEIGHBOR_SHIFTS:
        neighbor = np.roll(depth, shift, axis=axis)
        # np.roll wraps around, so the border row or column has no real neighbor there.
        border = [slice(None), slice(None)]
        border[axis] = 0 if shift == 1 else -1
        neighbor[tuple(border)] = 0.0
        jump = np.where((depth > 0) & (neighbor > 0), np.abs(neighbor - depth), 0.0)
        bigger = jump > largest_jump
        largest_jump[bigger] = jump[bigger]
        other_side[bigger] = neighbor[bigger]
    return largest_jump, other_side


def add_edge_artifacts(
    depth: np.ndarray, rng: np.random.Generator, config: CameraConfig
) -> np.ndarray:
    """Mixed pixels: some pixels beside a depth jump read a value between the two surfaces."""
    largest_jump, other_side = _largest_neighbor_jump(depth)
    mixed = (largest_jump > config.edge_jump) & (
        rng.random(depth.shape) < config.edge_artifact_fraction
    )
    blend = rng.uniform(0.2, 0.8, depth.shape)
    return np.where(mixed, depth + blend * (other_side - depth), depth)


def flying_pixel_mask(depth: np.ndarray, max_jump: float) -> np.ndarray:
    """The driver's flying-pixel filter, as depth SDKs ship one: pixels whose depth
    jumps by more than max_jump from a neighbor.

    A mixed pixel lies between two surfaces, so it differs from both neighbors.
    The filter also takes the true pixels on either side of each silhouette, a
    band one or two pixels wide. Without it, mixed pixels land in the space behind
    objects, where no later ray can clear them.
    """
    largest_jump, _ = _largest_neighbor_jump(depth)
    return largest_jump > max_jump


def add_noise(depth: np.ndarray, rng: np.random.Generator, config: CameraConfig) -> np.ndarray:
    """Edge mixing, axial noise, quantization and dropout. Pixels with no return stay 0."""
    valid = depth > 0
    noisy = add_edge_artifacts(depth, rng, config)
    sigma = config.noise_base + config.noise_quadratic * (noisy - config.noise_reference_depth) ** 2
    noisy = noisy + sigma * rng.standard_normal(depth.shape)
    if config.quantization > 0:
        noisy = np.round(noisy / config.quantization) * config.quantization
    valid &= rng.random(depth.shape) >= config.dropout_fraction
    return np.where(valid, noisy, 0.0).astype(np.float32)


def back_project(
    depth: np.ndarray,
    intrinsics: CameraIntrinsics,
    position: np.ndarray,
    rotation: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """World points (N, 3) of the masked pixels, in row-major pixel order."""
    rows, cols = np.nonzero(mask)
    d = depth[rows, cols].astype(float)
    x = (cols - intrinsics.cx) / intrinsics.fx * d
    y = -(rows - intrinsics.cy) / intrinsics.fy * d
    return np.column_stack([x, y, -d]) @ rotation.T + position


class DepthCamera:
    """One of the scene's depth cameras. Call `close` (or use `with`) to free the renderer."""

    def __init__(self, scene: Scene, camera_config: CameraConfig | None = None, view: int = 0):
        self.scene = scene
        self.config = camera_config or scene.config.camera.views()[view]
        self._camera_id = scene.model.camera(camera_name(view)).id
        self._view = view
        self.intrinsics = camera_intrinsics(self.config)
        self._renderer = mujoco.Renderer(scene.model, self.config.height, self.config.width)
        self._options = mujoco.MjvOption()
        self._options.geomgroup[:] = 0
        self._options.geomgroup[COLLISION_GROUP] = 1
        self._options.sitegroup[:] = 0
        # MuJoCo collides meshes as their hulls, so render the hulls too (D4).
        self._options.flags[mujoco.mjtVisFlag.mjVIS_CONVEXHULL] = 1

    def close(self) -> None:
        self._renderer.close()

    def __enter__(self) -> DepthCamera:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def true_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Ground-truth camera position and world-from-camera rotation."""
        camera_id = self._camera_id
        # Recomputed from the model so it is valid even before any forward pass.
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, self.scene.model.cam_quat[camera_id])
        return self.scene.model.cam_pos[camera_id].copy(), rotation.reshape(3, 3)

    def render(self) -> tuple[np.ndarray, np.ndarray]:
        """Noise-free depth (H, W), 0 without a return, and body id per pixel, -1 for background."""
        mujoco.mj_forward(self.scene.model, self.scene.data)
        self._renderer.update_scene(self.scene.data, self._camera_id, self._options)

        self._renderer.enable_depth_rendering()
        depth = self._renderer.render().copy()
        self._renderer.disable_depth_rendering()

        self._renderer.enable_segmentation_rendering()
        segmentation = self._renderer.render().copy()
        self._renderer.disable_segmentation_rendering()

        geom_ids = segmentation[..., 0]
        is_geom = segmentation[..., 1] == mujoco.mjtObj.mjOBJ_GEOM
        body_ids = np.full(geom_ids.shape, -1, dtype=np.int32)
        body_ids[is_geom] = self.scene.model.geom_bodyid[geom_ids[is_geom]]

        in_range = (depth >= self.config.min_range) & (depth <= self.config.max_range)
        depth = np.where(is_geom & in_range, depth, 0.0).astype(np.float32)
        return depth, body_ids

    def capture(
        self,
        rng: np.random.Generator,
        extrinsic_error: ExtrinsicError | None = None,
        excluded_body_ids: Iterable[int] = (),
        robot_filter: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> SensorFrame:
        """One noisy frame. Points of the robot and of `excluded_body_ids` are dropped (D2).

        The robot is found by the segmentation image, or with `robot_filter`, which
        takes world points (N, 3) and returns the mask of those on the robot.

        The frame reports the believed camera pose, as a real system would, so the
        calibration error shows up in the points and in the map.
        """
        error = extrinsic_error or no_extrinsic_error()
        clean_depth, body_ids = self.render()
        # A biased sensor reads every surface a little long or short, before its noise.
        biased_depth = clean_depth * np.float32(self.scene.imperfections.depth_scale(self._view))
        depth = add_noise(biased_depth, rng, self.config)

        true_position, true_rotation = self.true_pose()
        position = true_position + error.translation
        rotation = error.rotation @ true_rotation

        if self.config.flying_pixel_jump > 0:
            # A filtered pixel carries no trusted depth, so like dropout it clears nothing.
            depth = np.where(flying_pixel_mask(depth, self.config.flying_pixel_jump), 0.0, depth)

        valid = depth > 0
        if robot_filter is None:
            robot_mask = valid & np.isin(body_ids, list(self.scene.robot_body_ids))
        else:
            robot_mask = np.zeros_like(valid)
            robot_mask[valid] = robot_filter(back_project(depth, self.intrinsics, position, rotation, valid))
        removed = robot_mask | (valid & np.isin(body_ids, [int(i) for i in excluded_body_ids]))
        keep = valid & ~removed

        # Rays that clear space without a hit: up to the robot or a held object,
        # and up to max range where nothing is within range. A pixel lost to
        # dropout carries no information, so it clears nothing.
        removed_endpoints = back_project(depth, self.intrinsics, position, rotation, removed)
        empty_endpoints = self._max_range_endpoints(clean_depth == 0, position, rotation)
        return SensorFrame(
            depth=depth,
            body_ids=body_ids,
            intrinsics=self.intrinsics,
            camera_position=position,
            camera_rotation=rotation,
            robot_mask=robot_mask,
            points=back_project(depth, self.intrinsics, position, rotation, keep),
            point_body_ids=body_ids[keep].astype(np.int32),
            arm_qpos=self.scene.reported_arm_qpos,
            free_ray_endpoints=np.vstack([removed_endpoints, empty_endpoints]),
        )

    def _max_range_endpoints(
        self, mask: np.ndarray, position: np.ndarray, rotation: np.ndarray
    ) -> np.ndarray:
        """Points at max range along the rays of the masked pixels."""
        rows, cols = np.nonzero(mask)
        directions = np.column_stack(
            [
                (cols - self.intrinsics.cx) / self.intrinsics.fx,
                -(rows - self.intrinsics.cy) / self.intrinsics.fy,
                -np.ones(len(rows)),
            ]
        )
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        return position + self.config.max_range * directions @ rotation.T
