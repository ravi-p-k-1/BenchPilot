"""Loads assets/scene.xml, renders the front (and wrist) camera, saves PNGs.

Also runs a quick physics-stability check: steps the sim with the plate starting
above the deck and reports whether it settles (velocity -> ~0) without blowing up.
"""

import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench_pilot.config import CAMERAS, IMG_H, IMG_W

REPO_ROOT = Path(__file__).resolve().parent.parent
SCENE_PATH = REPO_ROOT / "assets" / "scene.xml"
OUT_DIR = REPO_ROOT / "outputs" / "view_scene"


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)  # "home" keyframe
    mujoco.mj_forward(model, data)  # populate xpos/cam_xpos etc. before rendering

    renderer = mujoco.Renderer(model, height=IMG_H, width=IMG_W)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for cam in [*CAMERAS, "wrist"]:
        renderer.update_scene(data, camera=cam)
        frame = renderer.render()
        import cv2

        cv2.imwrite(str(OUT_DIR / f"{cam}.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        print(f"saved {cam} -> outputs/view_scene/{cam}.png")

    plate_body = model.body("plate").id
    print("\nPlate settling check (3s sim):")
    for t in range(int(3 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        if t % int(1 / model.opt.timestep) == 0:
            pos = data.xpos[plate_body]
            vel = np.linalg.norm(data.cvel[plate_body][3:])
            print(f"  t={t * model.opt.timestep:.2f}s  pos={pos}  lin_vel={vel:.4f}")

    final_vel = np.linalg.norm(data.cvel[plate_body][3:])
    print(f"\nFinal linear velocity: {final_vel:.5f} m/s ({'settled' if final_vel < 0.01 else 'NOT settled'})")

    renderer.update_scene(data, camera="front")
    frame = renderer.render()
    import cv2

    cv2.imwrite(str(OUT_DIR / "front_settled.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    print("saved front_settled -> outputs/view_scene/front_settled.png")


if __name__ == "__main__":
    main()
