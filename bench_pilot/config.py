"""Shared constants. Import from here — never hard-code rates, sizes, or names."""

PHYSICS_DT = 0.002  # seconds, MuJoCo physics timestep
CONTROL_HZ = 30  # control/record rate; policy step = 1 / CONTROL_HZ seconds
IMG_H = 240
IMG_W = 320
CAMERAS = ["front"]

# Fixed held-out evaluation seeds — never trained on.
EVAL_SEEDS = list(range(10_000, 10_050))

# Rendering backend decision from A1 (scripts/bench_render.py): glfw hit >=60 FPS on a
# minimal scene (box + plane), so recording happens on the laptop. EGL and OSMesa also
# passed and are used for headless runs (pytest, CI) since glfw needs a display (WSLg).
RENDER_BACKEND = "glfw"
HEADLESS_RENDER_BACKEND = "egl"
