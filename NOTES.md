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

## A2 — The lab scene

**Panda vendoring.** Sparse-cloned `franka_emika_panda` from
`google-deepmind/mujoco_menagerie` (not the whole multi-robot repo) into
`assets/panda/`. Only took `panda.xml` + its meshes + `LICENSE` — skipped the MJX
variants, standalone `hand.xml`/`panda_nohand.xml`, and the 2.2MB preview PNG, none of
which we use. ~33MB of meshes, acceptable to vendor per `PLAN.md` section 4 (not a
dataset/checkpoint, so not gitignored).

**Gripper widened**: finger joint range `0 0.04` -> `0 0.046` (80mm -> 92mm total
opening, clears the >=90mm target). Also updated actuator8's `gainprm` to
`0.046*100/255=0.01803921569` (was tuned for the old 0.04 range) and the `home`
keyframe's finger qpos, so the existing 0-255 ctrl scale still maps correctly across
the new full range.

**MuJoCo include quirk (cost ~20min to track down):** a `<compiler meshdir="...">`
declared *inside* a file that gets `<include>`d from elsewhere is silently ignored --
MuJoCo resolves that included file's mesh `file="..."` paths directly relative to the
included file's own directory, with no meshdir applied at all. Confirmed via a minimal
repro before touching the real files. Fix: flattened `assets/panda/assets/*.{stl,obj}`
up into `assets/panda/` directly (beside `panda.xml`) instead of fighting it, and
dropped the now-misleading `meshdir` attribute. Also hit a silent-wrong-camera bug from
forgetting `mujoco.mj_forward()` after `mj_resetDataKeyframe()` -- without it,
`cam_xpos`/`cam_xmat` (and all body world poses) stay at zero-initialized defaults, so
rendering silently uses a degenerate camera pose instead of erroring.

**Scene layout**: robot at the origin; four stations (deck, reader, incubator, hotel)
as static platforms with a 4-wall nest sized to the plate's footprint + 10mm clearance,
positioned in an arc within the Panda's ~0.855m reach. Incubator gets a translucent
visual-only shell (no collision) to read as an enclosure; hotel gets two blank shelves
stacked above its nest for the "rack" look. None of this is mechanized (doors,
occupancy) -- that's Part B.

**Validation** (`scripts/view_scene.py`): scene loads; plate dropped from z=0.15 settles
at z=0.0572 (matches the predicted deck-top 0.05 + plate-half-thickness 0.0072 almost
exactly) with 0.0 residual velocity -- no jitter, settles cleanly. `front` camera frames
the robot and all four stations correctly (verified visually).

**Rendering FPS re-check on the real scene -- big finding.** A1's single-box benchmark
hit 57-63 FPS on all three backends. On the real scene (robot + stations + plate): only
**~7.6 FPS** on both `egl` and `glfw` (nearly identical between backends -- a strong
signal the bottleneck isn't GPU compute). Confirmed via a quick experiment: hiding all
visual meshes and rendering collision-geoms-only still only reached **~19.4 FPS**, and
`nvidia-smi` showed just ~10% GPU utilization throughout. Root cause: WSL2's GPU
passthrough has real per-draw-call overhead, and the vendored Panda is ~67 separate
mesh pieces per frame vs A1's single box -- this is a draw-call-count problem, not a
raw rendering-power problem, so no quick fix (merging/simplifying meshes would help but
is real engineering effort, not attempted given the Dec 13-14 timeline).

Isolated physics from rendering to make sure the expert/eval loop itself isn't
affected: `mj_step` alone runs at **~78,000 FPS** -- stepping the simulation is not the
bottleneck at all, only image capture is.

**Decision (per A1's original rule, <30 FPS tier):** `RECORD_IMAGES_LOCALLY = False` in
`config.py`. A3's recorder records state+actions locally at full speed; rendering
dataset images becomes a separate replay pass (on EC2, or locally at ~7-19 FPS if that
proves acceptable for the dataset size we need) -- **added as an A3 task**, exactly as
A1's spec anticipated for this tier. Does not block A3's actual expert-development work
since the expert loop itself is physics-only, not render-bound.

**Grasp check** (`scripts/grasp_check.py`): placed the plate at the home-pose gripper's
grasp point (~0.1m along the hand's approach axis from the hand origin, oriented so
the plate's 85.48mm short axis -- not the 127.76mm long axis -- aligns with the
fingers' opening direction, since 92mm max opening can't span the long axis), then
closed the gripper. **First attempt failed**: a 1s closing ramp was slower than the
plate's free fall (nothing supports it mid-air without A3's descend-then-close IK, and
it reaches the floor in ~0.33s), so the fingers closed on empty air after the plate had
already dropped clear -- ended up flat on the floor, 0.52m below where it started.
Fixed by closing over 0.1s instead (real gripper closing speed is fast regardless; the
needed travel is tiny, ~3.3mm per finger from fully-open to touching the plate).
**Second attempt succeeded**: plate held at z~0.50 (vs. its ~0.52 start, so caught
after only ~2cm of fall), final velocity ~0.0007 m/s, 16 sustained contacts, and a
zoomed-in render confirms it visually -- held level between the fingertip pads, not
clipped through, not launched.

## A3 — Env, scripted expert, and recorder (IN PROGRESS, not cleared)

**Built:** `bench_pilot/ik.py` (damped least-squares, Jacobian-based), `bench_pilot/env.py`
(Gymnasium `reset`/`step`, 8-dim state obs, images off by default per
`RECORD_IMAGES_LOCALLY`), `bench_pilot/expert.py` (scripted pick-and-place),
`scripts/eval_expert.py` (gate-check script). Unit tests for `ik.py` (converges on
current pose and on a perturbed target) and `env.py` (obs shapes, seed
reproducibility, 600-step truncation) all pass.

**Current result: 52/100 (52%) on `EXPERT_TRAIN_SEEDS`.** CLAUDE.md requires >=95%
before this is used for data -- **NOT CLEARED. `record.py` has not been built yet**,
deliberately, since there's nothing valid to record until this bar is cleared.

**The debugging path here was long** (this consumed most of a session) and found
four real, non-obvious bugs, in order:

1. **A2's deck nest walls conflicted with A3's task.** The plate's randomized yaw
   (+/-15deg) means the gripper must rotate to match it, but the nest walls stay
   axis-aligned -- a rotated open-gripper footprint doesn't fit the same axis-aligned
   opening an unrotated approach would, clipping a wall corner and jamming the
   fingers (confirmed via `data.ncon`/contact geom names: the fingertip pads were
   contacting the wall AND the plate simultaneously). Fix: removed the deck's walls
   entirely -- `PLAN.md` section 3 only calls it a "pickup zone", not a nest; only the
   reader genuinely needs confinement, and the expert always re-orients to yaw=0
   before approaching the reader, so it never hits this at an angle.
2. **The stock Panda position actuators have a real steady-state gravity-sag error**
   (gainprm=kp, no gravity compensation -- intentional, that's Part C's job, not this
   scripted expert's) -- a joint-space residual of ~0.037 rad that plateaus rather
   than converging to zero, translating to several cm at the hand. Re-solving IK from
   the current state every step does NOT fix this on its own: `solve_ik` is a pure
   kinematic solve, so it converges to the identical joint target regardless of how
   well the actuator tracks it -- confirmed by tracing the Cartesian error through a
   descent phase and watching it plateau at a nonzero value instead of shrinking to
   zero. What actually cancels it is tracking the OBSERVED Cartesian error and
   nudging the commanded target further each step (integral-style correction),
   clamped (+/-8cm) so a large transient error during a big transit move can't wind
   it up into an unreachable target.
3. **Continuous per-step correction, while necessary for the approach, actively
   shook a marginal grip loose over hundreds of steps once the plate was grasped.**
   The grip reliably survived lift/reorient but consistently failed partway through
   the long lateral transit to the reader -- traced it to the integral correction's
   continuous small target nudges accumulating into enough jitter to walk the plate
   out from between the fingers, well after the grasp looked secure. Fix: switch to
   solving ONCE per phase and holding that joint target rock-steady once the plate
   is actually grasped, with a single delayed mid-phase correction (not continuous)
   to still cancel gravity sag.
4. **Large one-shot commanded jumps (the ~15cm descent to the plate, the ~0.5m
   lateral transit to the reader) let transient joint-space wobble disturb the grip
   or brush the plate before the gripper was even in position.** Fix: staged each
   into several smaller waypoints instead of one big jump.

**Grasp clearance recalibrated empirically.** `GRASP_CLEARANCE_M` (hand-origin-to-
grasp-point offset) moved from grasp_check.py's analytical estimate of 0.10 to 0.11,
found by sweeping 0.085-0.11 and checking contact geom names directly: 0.10
reliably caught the finger's main collision mesh (not just the small fingertip pads)
on the deck platform floor; 0.11 was the first value with zero platform contacts
while still touching the plate. The pad-offset geometry computed from hand.xml's
fingertip_pad_collision_* positions (~0.098-0.108m range) undershot what the actual
collision mesh needed by about a centimeter -- worth remembering if this gets
revisited, since the analytical number looked reasonable but wasn't quite right.

**Tried and reverted (both measured, both worse -- recorded so they don't get
re-attempted blind):**
- A velocity-based settling trigger for the single mid-phase correction (wait for
  the hand to actually stop moving, with a multi-step debounce against underdamped
  oscillation at gains 2000-4500, instead of a guessed fixed step) measured 41/100
  with more large outliers, vs the fixed-step version's 52/100. Reverted.
- Replacing the discrete transit waypoints with one continuously-interpolated
  reference trajectory (small per-step increments, in principle less prone to the
  big-jump wobble in point 4 above). This genuinely tracked MORE accurately in
  isolation (~5-7mm vs ~1.4-2.3cm) but scored WORSE overall (best case 0/100) --
  traced it to where the plate physically touches down mid-descent (a contact/slide
  event right as weight transfers from gripper to platform) being the dominant error
  source, not hand-tracking precision, and that didn't improve with a smoother
  approach path. Also hit and fixed two implementation bugs along the way worth
  remembering: (a) a diagonal straight-line interpolation (not lateral-then-descend)
  dips low while still far from the target xy and clips something near the robot's
  own base -- the two-segment "lateral at height, then descend at target xy" split
  from point 4 is load-bearing, not just a historical artifact; (b) a one-shot
  correction inside a per-step-recomputed trajectory must persist into the stored
  end-state, or the very next step silently recomputes the target fresh from the
  uncorrected endpoint and discards it.

**What's understood about the remaining gap:** of the ~48 failures at 52%, most
(~40) are "close misses" -- plate placement within 1.2-2.3cm of the 1cm tolerance,
with yaw/gripper/home-distance criteria already clean -- and a smaller number
(~8) are genuine drops/large misses (>3cm, up to ~19cm), likely specific
configurations (extreme yaw near the +/-15deg limit, or awkward IK solution
branches) that need their own investigation rather than a global parameter tweak.

**Next step:** this needs a fresh look, not more parameter sweeping on today's
approach -- candidates worth trying: addressing the touchdown contact/slide event
directly (e.g. a slower, more controlled final few mm of descent specifically
engineered around the contact event rather than just slower overall), investigating
the ~8 outlier seeds individually to see if they share a common cause, or
reconsidering whether the grasp itself needs to be more secure (less marginal width
margin) so transport and placement have more error budget to work with.

**Known rough edge, not blocking (A2):** the `wrist` camera (mounted in `panda.xml`'s `hand`
body) renders but clips through the hand's own geometry at its current offset
(`pos="0 0 0.05"`), showing a dark semi-transparent silhouette in part of the frame.
Cosmetic for now since `front` is the required camera and `wrist` is optional; revisit
the offset if `wrist` actually gets used.

