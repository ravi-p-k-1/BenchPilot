"""WSL2 MuJoCo rendering benchmark — decides whether datasets get recorded locally.

MUJOCO_GL selects the rendering backend at `mujoco` import time, so each backend
must run in its own subprocess (re-importing mujoco in-process won't switch it).
This script is both the orchestrator (default) and, with --worker, the subprocess
that actually renders one backend and reports its FPS.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench_pilot.config import IMG_H, IMG_W

BACKENDS = ["egl", "glfw", "osmesa"]
N_FRAMES = 300
OUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "bench_render"

# A box on a plane + one camera — the real scene is built in A2.
MINIMAL_MJCF = """
<mujoco>
  <visual>
    <global offwidth="{w}" offheight="{h}"/>
  </visual>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="1 1 0.1" rgba="0.8 0.8 0.8 1"/>
    <body pos="0 0 0.2">
      <joint type="free"/>
      <geom type="box" size="0.1 0.1 0.1" rgba="0.8 0.2 0.2 1"/>
    </body>
    <camera name="front" pos="0.8 0 0.5" xyaxes="0 1 0 -0.4 0 1"/>
  </worldbody>
</mujoco>
""".format(w=IMG_W, h=IMG_H)


def run_worker() -> None:
    """Renders N_FRAMES with whatever MUJOCO_GL is set in this process's env."""
    import mujoco

    model = mujoco.MjModel.from_xml_string(MINIMAL_MJCF)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=IMG_H, width=IMG_W)

    frame = None
    start = time.perf_counter()
    for _ in range(N_FRAMES):
        mujoco.mj_step(model, data)
        renderer.update_scene(data, camera="front")
        frame = renderer.render()
    elapsed = time.perf_counter() - start

    fps = N_FRAMES / elapsed
    print(f"FPS: {fps}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    backend = os.environ.get("MUJOCO_GL", "default")
    import cv2

    cv2.imwrite(str(OUT_DIR / f"{backend}.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))


def main() -> None:
    results: dict[str, float | None] = {}
    errors: dict[str, str] = {}

    for backend in BACKENDS:
        env = {**os.environ, "MUJOCO_GL": backend}
        proc = subprocess.run(
            [sys.executable, __file__, "--worker"],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if proc.returncode != 0:
            results[backend] = None
            errors[backend] = (proc.stderr.strip().splitlines() or ["unknown error"])[-1]
            continue
        fps_line = next((l for l in proc.stdout.splitlines() if l.startswith("FPS:")), None)
        results[backend] = float(fps_line.split(":")[1]) if fps_line else None
        if results[backend] is None:
            errors[backend] = "no FPS reported"

    print(f"\n{'backend':<10} {'FPS':>10}   result")
    print("-" * 40)
    for backend in BACKENDS:
        if results[backend] is not None:
            print(f"{backend:<10} {results[backend]:>10.1f}   ok -> outputs/bench_render/{backend}.png")
        else:
            print(f"{backend:<10} {'--':>10}   FAILED: {errors[backend]}")

    best_backend = max(
        (b for b in BACKENDS if results[b] is not None), key=lambda b: results[b], default=None
    )
    if best_backend is not None:
        print(f"\nBest working backend: {best_backend} ({results[best_backend]:.1f} FPS)")
    else:
        print("\nNo backend rendered successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.worker:
        run_worker()
    else:
        main()
