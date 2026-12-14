from pathlib import Path

import mujoco
import numpy as np

from bench_pilot.ik import ARM_JOINT_NAMES, solve_ik

SCENE_PATH = Path(__file__).resolve().parent.parent / "assets" / "scene.xml"


def _load():
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    return model, data


def test_solve_ik_converges_on_current_pose():
    model, data = _load()
    hand_id = model.body("hand").id
    pos, quat = data.xpos[hand_id].copy(), data.xquat[hand_id].copy()

    result = solve_ik(model, data, pos, quat)

    assert result.converged
    assert result.final_error < 1e-3


def test_solve_ik_reaches_a_perturbed_target():
    model, data = _load()
    hand_id = model.body("hand").id
    pos, quat = data.xpos[hand_id].copy(), data.xquat[hand_id].copy()
    target_pos = pos + np.array([0.1, 0.0, -0.05])

    result = solve_ik(model, data, target_pos, quat)
    assert result.converged

    arm_qpos_adr = np.array([model.joint(n).qposadr[0] for n in ARM_JOINT_NAMES])
    data.qpos[arm_qpos_adr] = result.qpos
    mujoco.mj_forward(model, data)

    achieved = data.xpos[hand_id]
    assert np.linalg.norm(achieved - target_pos) < 1e-2
