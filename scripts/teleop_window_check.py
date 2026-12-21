"""A5 pre-check: does an interactive, on-screen GLFW window with real keyboard
focus actually work in this WSL2/WSLg setup? Everything rendered so far this
project (A2's scene checks, recorded episode images) used MuJoCo's OFFSCREEN
renderer -- draws into a buffer, saves a PNG/video, never opens a real window.
Teleop needs the other kind: a live window a human can actually see and type
into. This script is a minimal, standalone check of exactly that, before writing
the real teleop control loop in bench_pilot/teleop/.

Must be run by a human directly (not through an automated tool) -- there's a real
window to look at and real keys to press.

Usage: python scripts/teleop_window_check.py
Expected: a window titled "BenchPilot teleop window check" appears showing the
scene. Press any key -- the terminal should print which key was detected. Press
Esc, or just wait 20s, to exit.
"""

import sys
import time
from pathlib import Path

import glfw
import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

SCENE_PATH = Path(__file__).resolve().parent.parent / "assets" / "scene.xml"


def main() -> None:
    if not glfw.init():
        raise RuntimeError("glfw.init() failed -- WSLg GUI support may not be working")

    window = glfw.create_window(800, 600, "BenchPilot teleop window check", None, None)
    if not window:
        glfw.terminate()
        raise RuntimeError("glfw.create_window() failed")
    glfw.make_context_current(window)

    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.distance = 2.0
    cam.azimuth = 120
    cam.elevation = -20
    opt = mujoco.MjvOption()
    mujoco.mjv_defaultOption(opt)
    scene = mujoco.MjvScene(model, maxgeom=10000)
    context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)

    last_key = {"value": None}

    def key_callback(_window, key, _scancode, action, _mods):
        if action == glfw.PRESS:
            last_key["value"] = key
            name = chr(key) if 32 <= key < 127 else f"code={key}"
            print(f"Key pressed: {name}")

    glfw.set_key_callback(window, key_callback)

    print("Window should now be visible on your desktop.")
    print("Click into it, then press any key -- this terminal should print it.")
    print("Press Esc, or wait 20s, to exit.")

    start = time.time()
    while not glfw.window_should_close(window) and time.time() - start < 20:
        glfw.poll_events()
        width, height = glfw.get_framebuffer_size(window)
        viewport = mujoco.MjrRect(0, 0, width, height)
        mujoco.mjv_updateScene(model, data, opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, scene)
        mujoco.mjr_render(viewport, scene, context)
        glfw.swap_buffers(window)
        if last_key["value"] == glfw.KEY_ESCAPE:
            break

    glfw.terminate()

    if last_key["value"] is not None:
        print("RESULT: window displayed and keyboard input WORKED.")
    else:
        print("RESULT: window may have displayed, but no keypress was detected.")


if __name__ == "__main__":
    main()
