"""Gymnasium env wrapping assets/scene.xml for the "deck-to-reader transfer" task.

action = 7 absolute joint position targets (radians) + 1 gripper width target
(meters, total two-finger opening, 0=closed to ~0.092=open).
observation.state = 7 joint positions + 1 gripper width (8,), matching PLAN.md section 2.
Images are omitted unless render_images=True (RECORD_IMAGES_LOCALLY is False -- A2's
rendering finding; real-scene FPS is too slow to capture images inline by default).
"""

from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from bench_pilot.config import (
    CAMERAS,
    CONTROL_HZ,
    DECK_RANDOMIZATION_XY_M,
    DECK_RANDOMIZATION_YAW_DEG,
    GRIPPER_OPEN_FRACTION,
    HOME_POS_TOL_M,
    IMG_H,
    IMG_W,
    MAX_EPISODE_STEPS,
    PHYSICS_DT,
    SUCCESS_POS_TOL_M,
    SUCCESS_YAW_TOL_DEG,
)
from bench_pilot.ik import ARM_JOINT_NAMES

SCENE_PATH = Path(__file__).resolve().parent.parent / "assets" / "scene.xml"
N_SUBSTEPS = round((1.0 / CONTROL_HZ) / PHYSICS_DT)


def _yaw_from_quat(quat: np.ndarray) -> float:
    """Rotation about world z, in radians, from a wxyz quaternion."""
    w, x, y, z = quat
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _angle_diff_deg(a_rad: float, b_rad: float) -> float:
    """Smallest difference between two angles, in degrees, wrapped to [0, 180]."""
    diff = np.degrees(a_rad - b_rad) % 360
    return min(diff, 360 - diff)


class BenchPilotEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, render_images: bool = False):
        self.render_images = render_images
        self.model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
        self.data = mujoco.MjData(self.model)

        self._arm_qpos_adr = np.array([self.model.joint(n).qposadr[0] for n in ARM_JOINT_NAMES])
        self._arm_dof_adr = np.array([self.model.joint(n).dofadr[0] for n in ARM_JOINT_NAMES])
        self._arm_actuator_ids = np.array(
            [self.model.actuator(f"actuator{i}").id for i in range(1, 8)]
        )
        self._gripper_actuator_id = self.model.actuator("actuator8").id
        self._finger1_qpos_adr = self.model.joint("finger_joint1").qposadr[0]
        self._finger2_qpos_adr = self.model.joint("finger_joint2").qposadr[0]
        self._finger_max = self.model.jnt_range[self.model.joint("finger_joint1").id][1]
        self._max_width = 2 * self._finger_max

        self._plate_qpos_adr = self.model.joint("plate_free").qposadr[0]
        self._plate_body_id = self.model.body("plate").id
        self._hand_body_id = self.model.body("hand").id
        self._reader_site_id = self.model.site("reader_nest_site").id
        self._left_finger_geom_ids = self._geom_ids_in_body("left_finger")
        self._right_finger_geom_ids = self._geom_ids_in_body("right_finger")
        self._plate_geom_id = self.model.geom("plate_body").id

        self._home_qpos = None  # set on first reset from keyframe 0
        self._home_hand_pos = None
        self._plate_home_pos = self.model.body("plate").pos.copy()
        self._steps = 0
        self._renderer = None

        arm_ranges = self.model.jnt_range[[self.model.joint(n).id for n in ARM_JOINT_NAMES]]
        self.action_space = spaces.Box(
            low=np.append(arm_ranges[:, 0], 0.0).astype(np.float32),
            high=np.append(arm_ranges[:, 1], self._max_width).astype(np.float32),
        )
        self.observation_space = spaces.Box(
            low=np.append(arm_ranges[:, 0], 0.0).astype(np.float32),
            high=np.append(arm_ranges[:, 1], self._max_width).astype(np.float32),
        )

    def _geom_ids_in_body(self, body_name: str) -> list[int]:
        body_id = self.model.body(body_name).id
        return [
            g
            for g in range(self.model.ngeom)
            if self.model.geom_bodyid[g] == body_id
        ]

    def _get_obs(self) -> np.ndarray:
        arm_qpos = self.data.qpos[self._arm_qpos_adr]
        width = self.data.qpos[self._finger1_qpos_adr] + self.data.qpos[self._finger2_qpos_adr]
        return np.append(arm_qpos, width).astype(np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)

        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        mujoco.mj_forward(self.model, self.data)
        if self._home_qpos is None:
            self._home_qpos = self.data.qpos[self._arm_qpos_adr].copy()
            self._home_hand_pos = self.data.xpos[self._hand_body_id].copy()

        dx, dy = self.np_random.uniform(-DECK_RANDOMIZATION_XY_M, DECK_RANDOMIZATION_XY_M, size=2)
        dyaw = np.radians(
            self.np_random.uniform(-DECK_RANDOMIZATION_YAW_DEG, DECK_RANDOMIZATION_YAW_DEG)
        )
        plate_pos = self._plate_home_pos + np.array([dx, dy, 0.0])
        plate_pos[2] = 0.0572  # deck platform top (0.05) + plate half-thickness (0.0072)
        plate_quat = np.array([np.cos(dyaw / 2), 0, 0, np.sin(dyaw / 2)])

        self.data.qpos[self._plate_qpos_adr : self._plate_qpos_adr + 3] = plate_pos
        self.data.qpos[self._plate_qpos_adr + 3 : self._plate_qpos_adr + 7] = plate_quat
        self.data.qvel[:] = 0
        mujoco.mj_forward(self.model, self.data)
        # a few settle steps to resolve any initial contact penetration from the
        # direct qpos placement above (not a real drop -- A2 showed free-fall from
        # height takes far longer than needed here, since we place it already at
        # its resting height).
        for _ in range(10):
            mujoco.mj_step(self.model, self.data)

        self._steps = 0
        obs = self._get_obs()
        info = {"success": False}
        return obs, info

    def step(self, action: np.ndarray):
        action = np.clip(action, self.action_space.low, self.action_space.high)
        arm_targets, width_target = action[:7], action[7]

        self.data.ctrl[self._arm_actuator_ids] = arm_targets
        finger_target = width_target / 2
        self.data.ctrl[self._gripper_actuator_id] = finger_target * 255 / self._finger_max

        for _ in range(N_SUBSTEPS):
            mujoco.mj_step(self.model, self.data)

        self._steps += 1
        obs = self._get_obs()
        success = self._check_success()
        terminated = bool(success)
        truncated = self._steps >= MAX_EPISODE_STEPS
        reward = 1.0 if terminated else 0.0
        info = {"success": success}
        return obs, reward, terminated, truncated, info

    def _check_success(self) -> bool:
        plate_pos = self.data.xpos[self._plate_body_id]
        site_pos = self.data.site_xpos[self._reader_site_id]
        pos_ok = np.linalg.norm(plate_pos[:2] - site_pos[:2]) < SUCCESS_POS_TOL_M

        plate_quat = self.data.xquat[self._plate_body_id]
        plate_yaw = _yaw_from_quat(plate_quat)
        # a rectangular plate looks the same rotated 180deg, so check both.
        yaw_ok = min(_angle_diff_deg(plate_yaw, 0), _angle_diff_deg(plate_yaw, np.pi)) < (
            SUCCESS_YAW_TOL_DEG
        )

        width = self.data.qpos[self._finger1_qpos_adr] + self.data.qpos[self._finger2_qpos_adr]
        gripper_open = width > GRIPPER_OPEN_FRACTION * self._max_width

        plate_not_touching_gripper = not self._plate_touching_gripper()

        hand_pos = self.data.xpos[self._hand_body_id]
        arm_home = np.linalg.norm(hand_pos - self._home_hand_pos) < HOME_POS_TOL_M

        return bool(pos_ok and yaw_ok and gripper_open and plate_not_touching_gripper and arm_home)

    def _plate_touching_gripper(self) -> bool:
        finger_geoms = set(self._left_finger_geom_ids) | set(self._right_finger_geom_ids)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            geoms = {c.geom1, c.geom2}
            if self._plate_geom_id in geoms and geoms & finger_geoms:
                return True
        return False

    def render(self) -> dict[str, np.ndarray]:
        if not self.render_images:
            raise RuntimeError("render_images=False; construct the env with render_images=True")
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=IMG_H, width=IMG_W)
        frames = {}
        for cam in CAMERAS:
            self._renderer.update_scene(self.data, camera=cam)
            frames[cam] = self._renderer.render().copy()
        return frames
