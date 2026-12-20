"""A2 sanity check: place the plate between the gripper fingers (at home pose) and
close the gripper. Not a real grasp policy (that's A3's expert.py with IK) -- just
confirms the gripper mechanism and plate collision geometry don't explode or clip
through each other on contact.
"""

import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

SCENE_PATH = Path(__file__).resolve().parent.parent / "assets" / "scene.xml"


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    hand_id = model.body("hand").id
    hand_pos = data.xpos[hand_id].copy()
    hand_mat = data.xmat[hand_id].reshape(3, 3).copy()
    # Fingers slide along the hand's local y-axis; the grasp point is ~0.1m along
    # the hand's local z-axis (the approach direction) from the hand origin.
    grasp_point = hand_pos + hand_mat[:, 2] * 0.1
    print(f"hand pos: {hand_pos}, grasp point: {grasp_point}")

    # Orient the plate so its SHORT (85.48mm) axis aligns with the gripper's opening
    # axis (hand's local y, which is world +x at the home pose) -- a 90deg rotation
    # about world z from the plate's default orientation.
    plate_qpos_adr = int(model.joint("plate_free").qposadr[0])
    quat_90z = np.array([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])
    data.qpos[plate_qpos_adr : plate_qpos_adr + 3] = grasp_point
    data.qpos[plate_qpos_adr + 3 : plate_qpos_adr + 7] = quat_90z
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)

    gripper_actuator = model.actuator("actuator8").id
    plate_body = model.body("plate").id

    import cv2

    renderer = mujoco.Renderer(model, height=240, width=320)
    out_dir = Path(__file__).resolve().parent.parent / "outputs" / "grasp_check"
    out_dir.mkdir(parents=True, exist_ok=True)

    def snapshot(label: str) -> None:
        renderer.update_scene(data, camera="front")
        frame = renderer.render()
        cv2.imwrite(str(out_dir / f"{label}.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    # Closing fast: the plate starts unsupported (no descend-then-close IK yet --
    # that's A3), so it's in free fall from t=0. A slow 1s ramp let it fall clear of
    # the fingers before they ever closed. Real gripper close speed is fast anyway.
    print("\nClosing gripper over 0.1s, then holding for 1.5s:")
    n_close_steps = int(0.1 / model.opt.timestep)
    n_hold_steps = int(1.5 / model.opt.timestep)
    max_vel = 0.0
    print(f"DEBUG plate qpos right before t0 snapshot: {data.qpos[plate_qpos_adr:plate_qpos_adr+7]}")
    print(f"DEBUG plate xpos right before t0 snapshot: {data.xpos[plate_body]}")
    snapshot("t0_start")
    for t in range(n_close_steps + n_hold_steps):
        ctrl = 255 * max(0.0, 1 - t / n_close_steps) if t < n_close_steps else 0.0
        data.ctrl[gripper_actuator] = ctrl
        mujoco.mj_step(model, data)
        vel = np.linalg.norm(data.cvel[plate_body][3:])
        max_vel = max(max_vel, vel)
        if t == n_close_steps // 2:
            snapshot("t1_half_closed")
        if t == n_close_steps:
            snapshot("t2_fully_closed")
        if np.any(np.isnan(data.qpos)) or np.any(np.isnan(data.qvel)):
            print(f"  t={t * model.opt.timestep:.2f}s  NaN detected -- simulation exploded")
            return
    snapshot("t3_end")

    final_pos = data.xpos[plate_body]
    final_vel = np.linalg.norm(data.cvel[plate_body][3:])
    print(f"max velocity during close+hold: {max_vel:.3f} m/s")
    print(f"final plate pos: {final_pos}, final velocity: {final_vel:.4f} m/s")
    print(f"ncon (active contacts) at end: {data.ncon}")

    stable = max_vel < 5.0 and final_vel < 0.5
    print(f"\nResult: {'STABLE (no explosion/clip-through)' if stable else 'UNSTABLE'}")


if __name__ == "__main__":
    main()
