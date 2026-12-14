"""Scripted pick-and-place expert: deck -> reader transfer.

Waypoint sequence, each a target Cartesian pose for the hand:

  home -> above plate -> descend -> close gripper (fast -- see grasp_check.py's
  finding that a slow close lets an unsupported plate fall clear) -> lift -> reorient
  wrist to yaw=0 (the plate is held rigidly, so it rotates with the wrist -- without
  this step a randomized +/-15deg start yaw would usually fail the 5deg placement
  tolerance) -> above reader -> descend -> open gripper -> retract -> home.

Four things this needed to get right, all found by debugging actual failures rather
than guessed up front:

1. The Panda's stock position actuators (gainprm=kp, no gravity compensation -- that's
   Part C's job, not this scripted expert's) have a real steady-state gravity-sag
   error under their own weight: a few cm at the hand. Re-solving IK from the current
   state alone does NOT fix this -- solve_ik is a pure kinematic solve, so it converges
   to the same exact joint target regardless of how well the actuators track it. What
   actually cancels the sag is tracking the OBSERVED Cartesian error (actual hand pose
   vs. the true desired pose) and nudging the commanded IK target further each step to
   compensate -- integral-style correction in Cartesian space, layered on top of (not
   inside) the stock actuators/gains, which stay untouched.
2. The approach phases (above_plate, descend_to_plate) track the plate's LIVE pose
   every step, not a single pose captured at plan() time right after reset. The
   descending gripper visibly nudges the plate before it's even grasped (a few cm, in
   testing) if the two are even slightly misaligned, and chasing a stale target makes
   that worse, not better. The grasp pose is frozen only once, the instant the
   close_gripper phase begins (the plate is static then; after that it moves with the
   gripper, so tracking it further would mean chasing the thing you're holding).
3. Once the plate is actually grasped, phases switch from continuous per-step IK
   re-solving to a single joint target solved once and held for the whole phase.
   Re-solving every step (needed during the approach, to cancel gravity-sag error
   precisely) turned out to inject enough continuous micro-correction jitter into the
   held joint targets to shake a marginally-gripped plate loose over a few hundred
   steps -- found by watching the grip survive lift/reorient but consistently fail
   partway through the long lateral transit to the reader, well after the actual
   grasp looked secure. Precision matters for threading the approach; it doesn't
   matter for just holding still.
4. Large one-shot moves (a ~15cm descent, a ~0.5m lateral transit) are split into
   several smaller staged waypoints rather than one big commanded jump -- a single
   large jump lets transient joint-space overshoot/wobble (the coupled 7-joint PD
   response doesn't trace a perfectly straight Cartesian path) disturb the grip or
   brush the plate's edge before the gripper is even at the right spot.

Current result: 52/100 on EXPERT_TRAIN_SEEDS (config.py), short of the >=95% bar
CLAUDE.md requires before this can be used for recording. NOT YET CLEARED FOR A3's
recorder -- see NOTES.md for the full status and what's understood about the gap.

Tried and reverted (documented so this doesn't get re-attempted blind): replacing the
discrete transit_33/66/above_reader/descend_reader_60/30/descend_to_reader waypoints
with one continuously-interpolated reference trajectory (smaller per-step increments,
in principle less prone to the big-jump wobble in point 4). It measured WORSE (best
case 0/100, vs this file's 52/100) even though the trajectory itself tracked more
accurately (~5-7mm, better than this file's ~1.4-2.3cm) -- the dominant error source
turned out to be where the plate physically touches down mid-descent (a contact/slide
event), not hand-tracking precision, and that didn't improve with a smoother approach
path. A velocity-based settling trigger for the single mid-phase correction below
(wait for genuine stillness, with a multi-step debounce against underdamped
oscillation, instead of a guessed fixed step) was also tried and also measured worse
(41/100, more outliers) -- reverted too.
"""

import mujoco
import numpy as np

from bench_pilot.env import BenchPilotEnv
from bench_pilot.ik import solve_ik

HOVER_CLEARANCE_M = 0.15  # height above the plate/nest for approach waypoints
GRASP_CLEARANCE_M = 0.11  # empirically swept (0.085-0.11): 0.10 (grasp_check.py's
# estimate of the fingertip-pad-to-hand-origin distance) reliably caught the finger's
# main collision mesh on the deck platform floor; 0.11 was the first value with zero
# platform contacts while still touching the plate.

# (name, step_budget, gripper_width_fraction)
PHASES = [
    ("above_plate", 40, 1.0),
    ("descend_60", 30, 1.0),
    ("descend_30", 30, 1.0),
    ("descend_to_plate", 30, 1.0),
    ("close_gripper", 15, 0.0),
    ("lift", 40, 0.0),
    ("reorient", 40, 0.0),
    ("transit_33", 30, 0.0),
    ("transit_66", 30, 0.0),
    ("above_reader", 30, 0.0),
    ("descend_reader_60", 30, 0.0),
    ("descend_reader_30", 30, 0.0),
    ("descend_to_reader", 70, 0.0),
    ("open_gripper", 15, 1.0),
    ("retract", 40, 1.0),
    ("return_home", 60, 1.0),
]


def _plate_yaw(data, plate_body_id: int) -> float:
    quat = data.xquat[plate_body_id]
    return float(np.arctan2(2 * (quat[0] * quat[3]), 1 - 2 * (quat[3] ** 2)))


def _down_facing_quat(yaw: float) -> np.ndarray:
    """Quat for the hand pointing straight down, opening axis aligned with a plate
    whose short axis has been rotated `yaw` radians about world z (see NOTES.md)."""
    y_axis = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    z_axis = np.array([0.0, 0.0, -1.0])
    x_axis = np.cross(y_axis, z_axis)
    rot = np.column_stack([x_axis, y_axis, z_axis])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rot.flatten())
    return quat


_LIVE_TRACKED_PHASES = {"above_plate", "descend_60", "descend_30", "descend_to_plate"}


class ScriptedExpert:
    def __init__(self, env: BenchPilotEnv):
        self.env = env
        self._phase_idx = 0
        self._phase_step = 0
        self._commanded_pos = None
        self._reader_pos = None
        self._static_targets: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._held_joint_targets: dict[int, np.ndarray] = {}  # phase_idx -> solved q, cached once

    def plan(self) -> None:
        """Only captures the (static) reader position -- the plate's pose is tracked
        live until the grasp, see module docstring."""
        self._reader_pos = self.env.data.site_xpos[self.env._reader_site_id].copy()
        self._phase_idx = 0
        self._phase_step = 0
        self._commanded_pos = None
        self._static_targets = {}
        self._held_joint_targets = {}

    _DESCENT_HEIGHT_FRACTION = {
        "above_plate": 1.0,
        "descend_60": 0.6,
        "descend_30": 0.3,
        "descend_to_plate": 0.0,
    }

    def _live_plate_target(self, phase_name: str) -> tuple[np.ndarray, np.ndarray]:
        env = self.env
        plate_pos = env.data.xpos[env._plate_body_id].copy()
        grasp_quat = _down_facing_quat(_plate_yaw(env.data, env._plate_body_id))
        height = GRASP_CLEARANCE_M + self._DESCENT_HEIGHT_FRACTION[phase_name] * HOVER_CLEARANCE_M
        return plate_pos + np.array([0, 0, height]), grasp_quat

    def _capture_grasp_and_build_static_targets(self) -> None:
        env = self.env
        plate_pos = env.data.xpos[env._plate_body_id].copy()
        grasp_quat = _down_facing_quat(_plate_yaw(env.data, env._plate_body_id))
        place_quat = _down_facing_quat(0.0)

        lifted = (plate_pos + np.array([0, 0, GRASP_CLEARANCE_M + HOVER_CLEARANCE_M]), grasp_quat)
        reoriented = (plate_pos + np.array([0, 0, GRASP_CLEARANCE_M + HOVER_CLEARANCE_M]), place_quat)

        def at_reader_height(height_fraction: float) -> tuple[np.ndarray, np.ndarray]:
            height = GRASP_CLEARANCE_M + height_fraction * HOVER_CLEARANCE_M
            return self._reader_pos + np.array([0, 0, height]), place_quat

        above_reader = at_reader_height(1.0)
        at_reader = at_reader_height(0.0)

        # the lateral move from the plate's side to the reader's side can be ~0.5m+
        # -- same issue as the vertical descents (point 4), so it's staged too.
        transit_start_xy = reoriented[0][:2]
        transit_end_xy = above_reader[0][:2]
        transit_height = reoriented[0][2]

        def transit_at(fraction: float) -> tuple[np.ndarray, np.ndarray]:
            xy = transit_start_xy + fraction * (transit_end_xy - transit_start_xy)
            return np.array([xy[0], xy[1], transit_height]), place_quat

        self._static_targets = {
            "close_gripper": (plate_pos + np.array([0, 0, GRASP_CLEARANCE_M]), grasp_quat),
            "lift": lifted,
            "reorient": reoriented,
            "transit_33": transit_at(1 / 3),
            "transit_66": transit_at(2 / 3),
            "above_reader": above_reader,
            "descend_reader_60": at_reader_height(0.6),
            "descend_reader_30": at_reader_height(0.3),
            "descend_to_reader": at_reader,
            "open_gripper": at_reader,
            "retract": above_reader,
        }

    def _get_target(self, phase_name: str) -> tuple[np.ndarray, np.ndarray] | None:
        if phase_name in self._DESCENT_HEIGHT_FRACTION:
            return self._live_plate_target(phase_name)
        if phase_name == "return_home":
            return None
        if phase_name == "close_gripper" and not self._static_targets:
            self._capture_grasp_and_build_static_targets()
        return self._static_targets[phase_name]

    def _continuous_corrected_target(self, phase_name: str) -> np.ndarray:
        """Per-step IK re-solve with Cartesian integral correction -- see module
        docstring point 1. Used only for the live-tracked approach phases, where
        precisely cancelling gravity-sag error actually matters."""
        env = self.env
        desired_pos, desired_quat = self._get_target(phase_name)
        current_q = env.data.qpos[env._arm_qpos_adr].copy()

        if self._commanded_pos is None:
            self._commanded_pos = desired_pos.copy()
        actual_hand_pos = env.data.xpos[env._hand_body_id].copy()
        error = desired_pos - actual_hand_pos
        self._commanded_pos = self._commanded_pos + 0.3 * error  # integral gain
        # clamp the correction itself (not the command) so a large transient error
        # during a big transit move can't wind the integral term up into an
        # unreachable target -- this should only ever need to cancel a few cm of
        # steady-state gravity sag, not chase a multi-cm-per-step transit lag.
        correction = np.clip(self._commanded_pos - desired_pos, -0.08, 0.08)
        self._commanded_pos = desired_pos + correction

        res = solve_ik(
            env.model, env.data, self._commanded_pos, desired_quat, q_init=current_q, max_iters=20
        )
        arm_q = res.qpos
        # solve_ik used env.data as scratch (its own internal mj_forward calls) --
        # restore the real current state before this action gets applied below.
        env.data.qpos[env._arm_qpos_adr] = current_q
        mujoco.mj_forward(env.model, env.data)
        return arm_q

    _MID_PHASE_REFINE_STEP = 18  # a single correction partway through, not continuous
    _REFINE_GAIN = 0.8

    def _held_target(self, phase_name: str) -> np.ndarray:
        """Solves once per phase and holds that joint target -- see module docstring
        point 3. Used for every phase once the plate is actually grasped.

        One exception: a SINGLE refinement (not per-step, which is what caused the
        jitter in point 3) at a fixed step partway through each phase, using the
        actual observed Cartesian error to cancel the gravity-sag error point 1
        describes. Without any refinement at all, placement position error sat
        consistently at 1.5-2.3cm (everything else -- yaw, gripper, home distance --
        was already clean), just over the 1cm success tolerance. See the module
        docstring for two alternatives that were tried here and measured worse."""
        env = self.env
        desired_pos, desired_quat = self._get_target(phase_name)

        if self._phase_idx not in self._held_joint_targets:
            current_q = env.data.qpos[env._arm_qpos_adr].copy()
            res = solve_ik(env.model, env.data, desired_pos, desired_quat, q_init=current_q, max_iters=50)
            env.data.qpos[env._arm_qpos_adr] = current_q
            mujoco.mj_forward(env.model, env.data)
            self._held_joint_targets[self._phase_idx] = res.qpos

        if self._phase_step == self._MID_PHASE_REFINE_STEP:
            actual_hand_pos = env.data.xpos[env._hand_body_id].copy()
            corrected_pos = desired_pos + self._REFINE_GAIN * (desired_pos - actual_hand_pos)
            current_q = env.data.qpos[env._arm_qpos_adr].copy()
            res = solve_ik(env.model, env.data, corrected_pos, desired_quat, q_init=current_q, max_iters=50)
            env.data.qpos[env._arm_qpos_adr] = current_q
            mujoco.mj_forward(env.model, env.data)
            self._held_joint_targets[self._phase_idx] = res.qpos

        return self._held_joint_targets[self._phase_idx]

    def act(self, obs: np.ndarray) -> np.ndarray:
        phase_name, steps, width_frac = PHASES[self._phase_idx]
        env = self.env

        if phase_name == "return_home":
            arm_q = env._home_qpos
        elif phase_name in _LIVE_TRACKED_PHASES:
            arm_q = self._continuous_corrected_target(phase_name)
        else:
            arm_q = self._held_target(phase_name)

        gripper_width = width_frac * env._max_width
        action = np.append(arm_q, gripper_width)

        self._phase_step += 1
        if self._phase_step >= steps and self._phase_idx < len(PHASES) - 1:
            self._phase_idx += 1
            self._phase_step = 0
            self._commanded_pos = None

        return action

    @property
    def done(self) -> bool:
        return self._phase_idx == len(PHASES) - 1 and self._phase_step >= PHASES[-1][1]


def run_episode(env: BenchPilotEnv, seed: int) -> bool:
    obs, info = env.reset(seed=seed)
    expert = ScriptedExpert(env)
    expert.plan()

    terminated, truncated = False, False
    while not (terminated or truncated):
        action = expert.act(obs)
        obs, reward, terminated, truncated, info = env.step(action)

    return bool(info["success"])
