"""Shared constants. Import from here — never hard-code rates, sizes, or names."""

PHYSICS_DT = 0.002  # seconds, MuJoCo physics timestep
CONTROL_HZ = 30  # control/record rate; policy step = 1 / CONTROL_HZ seconds
IMG_H = 240
IMG_W = 320
CAMERAS = ["front"]

# Fixed held-out evaluation seeds — never trained on.
EVAL_SEEDS = list(range(10_000, 10_050))

# Training seeds for the scripted expert's >=95%-success gate (A3), distinct from the
# held-out EVAL_SEEDS above so the gate never trains on (or peeks at) eval data.
EXPERT_TRAIN_SEEDS = list(range(0, 100))

# Seeds for human teleop demos (A5), deliberately far from EXPERT_TRAIN_SEEDS/
# EVAL_SEEDS above and with plenty of headroom below EVAL_SEEDS for scripted data
# to grow into (A6's scripted-full condition needs ~300 scripted episodes) without
# ever colliding with teleop's range.
TELEOP_SEED_START = 1000

# Teleop control step sizes (A5): how far the Cartesian target moves per control
# step (1/CONTROL_HZ seconds) while a key is held. First real test (0.004/0.03)
# consistently timed out at MAX_EPISODE_STEPS before completing deck->reader
# (~0.6m lateral + ~0.3-0.6m vertical round trip -- tight even in theory at that
# rate, before counting correction/learning-curve steps) -- raised both.
TELEOP_TRANSLATION_STEP_M = 0.008  # ~24cm/s at CONTROL_HZ=30
TELEOP_YAW_STEP_RAD = 0.05  # ~1.5 rad/s at CONTROL_HZ=30

# Task parameters (PLAN.md section 3, "deck-to-reader transfer").
MAX_EPISODE_STEPS = 600  # 20s at CONTROL_HZ=30
DECK_RANDOMIZATION_XY_M = 0.03  # +/-3cm
DECK_RANDOMIZATION_YAW_DEG = 15  # +/-15deg

# Success criteria.
SUCCESS_POS_TOL_M = 0.01  # plate center within 1cm of the reader nest site
SUCCESS_YAW_TOL_DEG = 5
HOME_POS_TOL_M = 0.05  # arm (hand body) within 5cm of its home-keyframe position
GRIPPER_OPEN_FRACTION = 0.8  # gripper width, as a fraction of max, counts as "open"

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
