# NOTES — BenchPilot

Running log of decisions, bugs, and fixes. Feeds the README and interview talking points.

## A1 — Environment setup + rendering benchmark

**Env:** `uv` venv, Python 3.12.3. `lerobot[training]==0.6.1` (pulls torch 2.11.0,
torchvision 0.26.0), `mujoco` 4.1.0, `gymnasium`, `opencv-python-headless`, `pytest`.
Frozen to `requirements.lock`.

**Known issue — torch sees no CUDA locally.** `torch==2.11.0` resolved to a `cu130`
(CUDA 13.0) build, but the Windows NVIDIA driver (566.07) only supports up to CUDA
12.7, so `torch.cuda.is_available()` is `False` even though `nvidia-smi` sees the GPU
fine. Not a blocker: MuJoCo's EGL rendering talks to the driver directly, independent
of torch's CUDA build, and A4 training runs on EC2 (laptop GPU was only ever meant for
inference/rendering per `CLAUDE.md`). **Will need fixing before running a trained
policy locally** (e.g. eval demo videos) — fix is to reinstall torch pinned to a
cu121/cu124/cu126 wheel instead of the default cu130 one.

**Rendering benchmark** (`scripts/bench_render.py`, 300 frames, 240x320, minimal
box-on-plane scene; needed `sudo apt install libosmesa6-dev libglfw3` first — WSL2
ships EGL but not OSMesa/GLFW's system libs):

| backend | FPS  | result |
|---|---|---|
| egl    | 57.2 | ok |
| glfw   | 62.8 | ok |
| osmesa | 59.2 | ok |

**Decision (per A1's rule: >=60 FPS -> record on laptop):** `glfw` clears the bar at
62.8 FPS -> `RENDER_BACKEND = "glfw"` in `config.py`, dataset recording happens on the
laptop, `wrist` camera is a live option for A2 (not ruled out by a <60 FPS result).
`egl` is kept as `HEADLESS_RENDER_BACKEND` for pytest/CI, since `glfw` needs a display
(WSLg provides one interactively via `DISPLAY=:0`, but CI/headless runs shouldn't
depend on that) and EGL doesn't.

**Caveat to revisit in A2:** this benchmark used a single box, not the real scene
(robot arm + multiple stations + plate). Actual FPS with the full scene will be lower
— re-check once A2's scene is built in case the margin above 60 FPS wasn't enough.

