"""Shared constants. Import from here — never hard-code rates, sizes, or names."""

PHYSICS_DT = 0.002  # seconds, MuJoCo physics timestep
CONTROL_HZ = 30  # control/record rate; policy step = 1 / CONTROL_HZ seconds
IMG_H = 240
IMG_W = 320
CAMERAS = ["front"]

# Fixed held-out evaluation seeds — never trained on.
EVAL_SEEDS = list(range(10_000, 10_050))

# Rendering backend: A1's benchmark (scripts/bench_render.py, a single box) cleared
# 60 FPS on glfw/egl/osmesa alike. A2's re-check on the REAL scene (scripts/view_scene.py)
# found only ~7.6-19 FPS regardless of backend -- WSL2 GPU-passthrough has significant
# per-draw-call overhead, and the vendored Panda is ~67 separate mesh pieces vs A1's one
# box. Confirmed it's draw-call count, not GPU compute (hiding all visual meshes, down to
# collision-only geoms, still only reached ~19 FPS; GPU utilization stayed ~10% throughout).
# Per A1's decision rule (<30 FPS): record state+actions locally at full speed (physics
# alone runs at ~78,000 FPS, so the scripted expert in A3 is not rendering-bound), and
# render dataset images in a separate replay pass -- on EC2, or at this reduced local FPS
# if that turns out to be fast enough in practice. RENDER_BACKEND is still used for that
# replay/render pass and for debug visualization (scripts/view_scene.py).
RENDER_BACKEND = "glfw"
HEADLESS_RENDER_BACKEND = "egl"
RECORD_IMAGES_LOCALLY = False
