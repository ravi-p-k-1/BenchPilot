from pathlib import Path

import mujoco
import numpy as np

SCENE_PATH = Path(__file__).resolve().parent.parent / "assets" / "scene.xml"


def test_scene_loads():
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    assert model.nq == 16  # 7 arm + 2 finger (panda) + 7 (plate freejoint)


def test_gripper_opens_at_least_90mm():
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    finger_range = model.jnt_range[model.joint("finger_joint1").id]
    assert finger_range[1] * 2 >= 0.090


def test_plate_settles_on_deck_without_jitter():
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    plate_id = model.body("plate").id

    for _ in range(int(2 / model.opt.timestep)):
        mujoco.mj_step(model, data)

    vel = np.linalg.norm(data.cvel[plate_id][3:])
    assert vel < 0.01, "plate should settle to near-zero velocity, not jitter"
    # deck platform top (0.05) + plate half-thickness (0.0072)
    assert abs(data.xpos[plate_id][2] - 0.0572) < 0.002
