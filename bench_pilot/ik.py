"""Damped least-squares inverse kinematics for the Panda's 7 arm joints.

Standard DLS IK: given a 6D pose error e (3 position + 3 orientation, as a rotation
vector), and the body Jacobian J (6x7, position+rotation rows x arm-joint columns),
solve for a joint update:

    dq = J^T (J J^T + lambda^2 I)^-1 e

The damping term (lambda) trades convergence speed for stability near singularities
(where J J^T is close to singular and a plain pseudo-inverse would blow up).
"""

from dataclasses import dataclass

import mujoco
import numpy as np

ARM_JOINT_NAMES = [f"joint{i}" for i in range(1, 8)]


def down_facing_quat(yaw: float) -> np.ndarray:
    """Quat for the hand pointing straight down, opening axis rotated `yaw`
    radians about world z. Shared by the scripted expert (expert.py) and
    keyboard teleop (teleop/keyboard_teleop.py) -- both drive the hand in this
    same top-down, yaw-only orientation convention."""
    y_axis = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    z_axis = np.array([0.0, 0.0, -1.0])
    x_axis = np.cross(y_axis, z_axis)
    rot = np.column_stack([x_axis, y_axis, z_axis])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rot.flatten())
    return quat


@dataclass
class IKResult:
    qpos: np.ndarray  # 7 arm joint angles
    converged: bool
    iterations: int
    final_error: float


def _quat_error(target_quat: np.ndarray, current_quat: np.ndarray) -> np.ndarray:
    """Rotation vector (axis * angle) taking current_quat to target_quat."""
    current_conj = current_quat * np.array([1, -1, -1, -1])
    current_conj /= np.linalg.norm(current_conj)
    err_quat = np.zeros(4)
    mujoco.mju_mulQuat(err_quat, target_quat, current_conj)
    if err_quat[0] < 0:  # shortest-path: keep w >= 0
        err_quat = -err_quat
    w = np.clip(err_quat[0], -1.0, 1.0)
    angle = 2.0 * np.arccos(w)
    sin_half = np.sqrt(max(1.0 - w * w, 0.0))
    if sin_half < 1e-8:
        return np.zeros(3)
    axis = err_quat[1:] / sin_half
    return axis * angle


def solve_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target_pos: np.ndarray,
    target_quat: np.ndarray,
    body_name: str = "hand",
    q_init: np.ndarray | None = None,
    max_iters: int = 100,
    pos_tol: float = 1e-3,
    rot_tol: float = 1e-2,
    damping: float = 0.05,
    max_step: float = 0.2,
) -> IKResult:
    """Solves for the 7 arm joint angles that bring `body_name` to the target pose.

    Mutates `data` (restores nothing) -- caller should treat `data` as scratch, or
    re-run mj_forward with the real qpos afterward.
    """
    arm_dof_adr = np.array([model.joint(n).dofadr[0] for n in ARM_JOINT_NAMES])
    arm_qpos_adr = np.array([model.joint(n).qposadr[0] for n in ARM_JOINT_NAMES])
    joint_ranges = np.array([model.jnt_range[model.joint(n).id] for n in ARM_JOINT_NAMES])
    body_id = model.body(body_name).id

    q = (
        q_init.copy()
        if q_init is not None
        else data.qpos[arm_qpos_adr].copy()
    )

    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))

    final_error = np.inf
    for it in range(max_iters):
        data.qpos[arm_qpos_adr] = q
        mujoco.mj_forward(model, data)

        pos_err = target_pos - data.xpos[body_id]
        rot_err = _quat_error(target_quat, data.xquat[body_id])
        error = np.concatenate([pos_err, rot_err])
        final_error = np.linalg.norm(error)
        if np.linalg.norm(pos_err) < pos_tol and np.linalg.norm(rot_err) < rot_tol:
            return IKResult(qpos=q, converged=True, iterations=it, final_error=final_error)

        mujoco.mj_jacBody(model, data, jacp, jacr, body_id)
        J = np.vstack([jacp[:, arm_dof_adr], jacr[:, arm_dof_adr]])  # 6x7

        JJt = J @ J.T + (damping**2) * np.eye(6)
        dq = J.T @ np.linalg.solve(JJt, error)

        step_norm = np.linalg.norm(dq)
        if step_norm > max_step:
            dq *= max_step / step_norm

        q = np.clip(q + dq, joint_ranges[:, 0], joint_ranges[:, 1])

    return IKResult(qpos=q, converged=False, iterations=max_iters, final_error=final_error)
