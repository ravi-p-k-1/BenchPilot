# BenchPilot code walkthrough (as of A3, 2026-12-14)

Line-by-line / block-by-block explanation of every file in the project so far, written so
Ravi can re-read it and ask follow-up questions, or use it to rehearse explaining the
codebase in an interview. Covers A0-A3 (environment setup, scene, IK, Gym env, scripted
expert). Does not cover A4+ (recording, training) or Part B/C, which don't exist yet.

---

## Repo shape

```
assets/          MJCF (MuJoCo XML) scene -- robot, plate, stations, cameras
bench_pilot/     Python package -- config, IK, Gym env, scripted expert
scripts/         one-off validation/benchmark scripts, not imported by anything
tests/           pytest, headless-safe
```

`assets/scene.xml` is the root MJCF file. It `<include>`s four files and adds a
floor/lights/skybox:

```xml
<include file="panda/panda.xml"/>
<include file="labware/plate.xml"/>
<include file="labware/stations.xml"/>
<include file="cameras.xml"/>
```

MuJoCo's `<include>` is literally textual -- it splices the child file's content into the
parent at that point, the way a C `#include` would. That matters for one real bug you hit:
`<compiler meshdir="...">` only applies to the file that declares it, not files it
includes-into. So `panda.xml`'s mesh `file="link0.stl"` paths resolve relative to
**panda.xml's own directory**, not scene.xml's -- which is why all the STL/OBJ meshes had
to be flattened to sit directly beside `panda.xml`. The comment at the top of `panda.xml`
documents exactly this.

---

## `assets/panda/panda.xml` -- the robot

**`<compiler angle="radian" autolimits="true"/>`** -- joint ranges in the file are in
radians, and bounds you don't explicitly set get inferred from range info (`autolimits`).

**`<option integrator="implicitfast"/>`** -- picks MuJoCo's semi-implicit integrator, which
is more stable for stiff systems like a position-controlled arm with contacts than the
default explicit Euler.

**`<default class="panda">` block** -- MuJoCo's default-class mechanism: instead of
repeating `armature="0.1" damping="1" axis="0 0 1" range="-2.8973 2.8973"` on all 7 joints,
you declare it once on the class and every `<joint>` in the file that doesn't override it
inherits those values. `armature` adds synthetic rotor inertia (models real gearbox/motor
inertia, which keeps the simulated joint from feeling unrealistically light). `<general
dyntype="none" biastype="affine" ...>` sets the actuator model type used later.

**`<default class="finger">`** -- this is the one deliberate deviation from the stock
Menagerie Panda: range widened from `0 0.04` to `0 0.046` (comment explains: stock gives
80mm total opening, too narrow for a 127.76x85.48mm plate; `0.046*2=92mm` clears the
>=90mm requirement in CLAUDE.md).

**`<default class="visual">` / `<default class="collision">`** -- every robot part has two
geoms: a `visual` one (detailed mesh, `contype="0" conaffinity="0"` so it never
participates in physics, `group="2"` so it can be toggled in the viewer) and a `collision`
one (coarser mesh or primitive box, `group="3"`, actually does physics). This is standard
practice -- detailed meshes are expensive and often non-convex, so you render the pretty
one and collide against a cheap simplified one.

**`fingertip_pad_collision_1..5`** -- five small boxes positioned at specific offsets on
each finger. These approximate the rubber fingertip pad's real contact patch with simple
convex boxes rather than relying on the full finger mesh, which is both faster and
numerically better-behaved for contact.

**`<asset>` block, mesh list** -- ~60 `<mesh file="...">` lines, repetitive by nature: each
robot link's visual appearance is actually several separate mesh pieces (different colored
sub-parts of the casing), while collision uses one mesh per link (`link0_c`, `link1_c`,
etc., or convex decomposition pieces for link5). That mesh-count asymmetry (1 collision
mesh vs. 5-11 visual meshes per link) is exactly what's referenced in `config.py`'s
rendering-backend comment -- this robot alone is ~67 draw calls.

**`<worldbody>` kinematic chain** -- this is the actual robot definition, one nested
`<body>` per link:
```
link0 -> link1 -> link2 -> link3 -> link4 -> link5 -> link6 -> link7 -> hand -> {left_finger, right_finger}
```
Each body has:
- `<inertial mass="..." pos="..." fullinertia="...">` -- real mass and inertia tensor
  values from Franka's spec (not guessed; these came with the Menagerie model)
- `<joint name="jointN" .../>` -- the revolute joint connecting it to its parent, some with
  narrower ranges than the class default (e.g. `joint4 range="-3.0718 -0.0698"` -- joint4
  physically can't pass through zero on a real Panda)
- visual geoms (colored mesh pieces) + one collision geom

**`<body name="hand" pos="0 0 0.107" quat="0.9238795 0 0 -0.3826834">`** -- the
end-effector body IK targets. The weird quaternion is a 45-degree twist baked into the
mount (the real Franka hand is rotated 45 degrees relative to link7 by design).

**`<camera name="wrist" pos="0 0 0.05" quat="0 1 0 0" fovy="60"/>`** -- your addition: a
camera rigidly attached to the hand, looking down the gripper's approach axis. Declaring
it as a child of `hand` means it moves with the hand automatically -- no extra code
needed, MuJoCo just recomputes its world pose from the kinematic tree every step.

**`left_finger` / `right_finger` bodies** -- each has `joint="finger_jointN" class="finger"`
(the widened slide joint) and the same visual/collision/fingertip-pad geom set, mirrored
(`right_finger` has `quat="0 0 0 1"` -- a 180-degree flip).

**`<tendon><fixed name="split">`** -- couples the two finger joints into one effective
tendon-length coordinate with `coef="0.5"` each, so a single actuator can drive "gripper
width" instead of needing two independent actuators that could drift apart.

**`<equality><joint joint1="finger_joint1" joint2="finger_joint2" .../>`** --
belt-and-suspenders constraint forcing the two finger positions to stay equal (mirrors a
real Panda's mechanically-linked fingers).

**`<actuator>` block** -- this is the physics worth knowing cold. Each arm joint gets:
```xml
<general ... gainprm="4500" biasprm="0 -4500 -450"/>
```
MuJoCo's general actuator force law is `force = gain_term - bias_term` where, for
`biastype="affine"`: `bias = biasprm[0] + biasprm[1]*length + biasprm[2]*velocity`, and
for this gain type, `gain_term = gainprm[0]*ctrl`. Substituting `biasprm="0 -4500 -450"`:
```
force = 4500*ctrl - (0 + (-4500)*q + (-450)*qvel)
      = 4500*(ctrl - q) - 450*qvel
```
That's a textbook **PD controller**: `Kp=4500` driving toward the commanded position
`ctrl`, `Kd=450` damping velocity. This is *just* a PD servo -- no gravity/Coriolis
feedforward term. That's the real source of the "gravity sag" problem `expert.py`'s
docstring talks about: a PD controller with finite stiffness always has nonzero
steady-state error under a constant disturbance torque (gravity), by definition --
`force=Kp*(ctrl-q)` only balances gravity once `q` has already drifted off `ctrl` by
`gravity_torque/Kp`. Adding a feedforward gravity-compensation term (`qfrc_bias`) is
literally Part C's job -- which is why CLAUDE.md fences it off from this scripted-expert
work.

**`actuator8`** (gripper): `gainprm="0.01803921569 0 0"` -- note the comment doing the
arithmetic: `0.046 * 100 / 255 = 0.0180...`, i.e. the actuator's native command range is
0-255 (an artifact of the original hardware driver protocol), remapped so `ctrl=255`
drives each finger to the new widened 0.046m limit.

**`<keyframe><key name="home" .../>`** -- a named default pose (`qpos`/`ctrl` pairs)
MuJoCo can reset to in one call (`mj_resetDataKeyframe`). This is the "home" position the
arm returns to at the start/end of every episode.

**`<contact><exclude .../>`** -- two exclusions. `link0`/`link1` is stock (adjacent links
in a kinematic chain visually/physically overlap at the joint and would self-collide
spuriously otherwise -- standard practice). `left_finger`/`right_finger` is the bug fix
you found: commanding the gripper fully closed with nothing between the fingers makes the
two finger meshes collide with each other (no real mechanical hard-stop is modeled),
producing ~80 simultaneous contact pairs and a permanently stuck gripper. Excluding that
pair doesn't affect real grasping, since an actual plate always stops the fingers first.

---

## `assets/labware/plate.xml` -- the microplate

A single rigid body: `<freejoint name="plate_free"/>` gives it full unconstrained 6-DOF
motion (3 position + 4 quaternion = 7 qpos values -- this is where `env.py`'s
`_plate_qpos_adr` indexing of `[adr : adr+3]` and `[adr+3 : adr+7]` comes from).
`diaginertia` is the closed-form solid-box inertia formula (`Ix = m/12*(b^2+c^2)`, etc.)
computed from the real SBS plate dimensions, not guessed. `condim="4"
friction="1.0 0.01 0.0001"` -- `condim=4` enables both sliding friction and torsional
friction at contact (needed so a resting plate doesn't spin freely under the gripper's
closing torque); the three friction coefficients are (sliding, torsional, rolling).

## `assets/labware/stations.xml` -- the four lab stations

Default classes for the repeated geometry (`station_platform`, `nest_wall_ns`,
`nest_wall_ew`) so each station's four bodies (`deck`, `reader`, `incubator`, `hotel`)
just reference a class instead of repeating box dimensions four times. The comment block
does real arithmetic to justify the wall placement: plate half-extents (0.06388, 0.04274)
+ 20mm clearance = nest half-size (0.08388, 0.06274) -- and explains *why* 20mm and not
the original 10mm: a 10mm clearance left only ~6.5mm of margin per side versus a ~1.5cm IK
positioning error, which physically wedged the gripper's open fingertip pads against the
nest walls instead of letting them close around the plate. `reader_nest_site` is a
massless `<site>` -- just a labeled point in space used purely as the success-check
reference position in `env.py`, not a physical object. The deck deliberately has **no**
nest walls -- the comment explains this was a real, found bug: the deck's randomized yaw
means the gripper approaches already rotated to match the plate, so a rotated gripper
footprint doesn't fit an axis-aligned nest opening the way the reader's does (the reader
is safe because the expert always re-orients the plate to yaw=0 before approaching it).

## `assets/cameras.xml`

One fixed `front` camera. `xyaxes` directly specifies the camera's local x and y basis
vectors in world coordinates (MuJoCo derives the camera's full orientation from two axes
rather than a quaternion here) -- the comment notes these were computed via a look-at
helper, not hand-typed.

---

## `bench_pilot/config.py`

Every tunable constant in the project lives here, imported everywhere rather than
hard-coded -- this is the mechanism behind CLAUDE.md's "all rates, sizes, camera names
live in config.py" rule, so a value only ever needs changing in one place.

- `PHYSICS_DT=0.002`, `CONTROL_HZ=30` -> the environment steps physics
  `N_SUBSTEPS = round((1/30)/0.002)` = 17 physics substeps per control step (computed in
  `env.py`). This is the classic "physics runs fast, control runs slow" pattern --
  standard in robotics sim, since contact-rich physics needs a small timestep for
  stability, but you don't want (or need) a policy issuing a new action every 2ms.
- `EVAL_SEEDS = range(10_000, 10_050)` vs `EXPERT_TRAIN_SEEDS = range(0, 100)` --
  deliberately disjoint ranges. This is the "don't train on your test set" principle
  applied to a scripted controller: the 95% gate is measured on seeds 0-99; final
  reported performance should eventually be checked on 10000-10049, which the
  expert-tuning process never looked at.
- `DECK_RANDOMIZATION_XY_M/YAW_DEG`, `SUCCESS_POS_TOL_M/YAW_DEG`, `HOME_POS_TOL_M`,
  `GRIPPER_OPEN_FRACTION` -- directly encode the task definition from `PLAN.md`.
- The long comment block at the bottom documents a real empirical finding (A1's benchmark
  passed >=60 FPS on a trivial scene; A2's re-check on the real scene only got 7.6-19 FPS)
  and the decision it drove (`RECORD_IMAGES_LOCALLY=False` -- record state/action only,
  render images in a separate pass later).

## `bench_pilot/ik.py`

Implements damped least-squares (DLS) inverse kinematics -- standard numerical IK, not
using any black-box solver.

- `ARM_JOINT_NAMES = [f"joint{i}" for i in range(1,8)]` -- the 7 arm joints, by name,
  excluding the 2 finger joints.
- `_quat_error` -- computes the rotation (as an axis-angle vector) needed to go from the
  current orientation to the target. `current_conj = current_quat * [1,-1,-1,-1]` negates
  the vector part of the quaternion, which is how you invert a unit quaternion cheaply.
  `mju_mulQuat(err_quat, target_quat, current_conj)` computes `target * current^-1` -- the
  rotation that, applied to current, gives target. The `if err_quat[0] < 0: err_quat =
  -err_quat` handles the double-cover property of quaternions (`q` and `-q` represent the
  same rotation) -- without it you could get the long way around instead of the short way.
  Then it converts the quaternion `(w, x, y, z)` to an axis-angle vector via
  `angle = 2*arccos(w)`, `axis = (x,y,z)/sin(angle/2)`, with a guard for the near-zero
  -rotation case (`sin_half < 1e-8`) to avoid dividing by zero.
- `solve_ik` -- the actual DLS loop:
  - Grabs the dof/qpos addresses and joint limits for just the 7 arm joints.
  - Loop up to `max_iters`: write the current guess `q` into `data.qpos`, call `mj_forward`
    to recompute the forward kinematics, measure the 6D error (3D position + 3D rotation
    vector), check convergence against separate position/rotation tolerances.
  - `mj_jacBody` gets the 3xnv position Jacobian and 3xnv rotation Jacobian for the whole
    model; slicing `[:, arm_dof_adr]` keeps only the 7 columns for the arm joints, giving
    a 6x7 Jacobian `J`.
  - `dq = J.T @ solve(J@J.T + lambda^2*I, error)` is exactly the damped pseudo-inverse
    formula from the docstring -- solving the normal equations in the smaller 6x6 space
    (cheaper than inverting a 7x7) and damping (`lambda^2*I`) prevents it from blowing up
    near a singularity, where `J@J.T` would otherwise be near-singular.
  - Step clamping (`max_step`) and joint-limit clamping (`np.clip` against `joint_ranges`)
    keep each iteration physically sane.
  - Returns an `IKResult` dataclass -- converged or not, how many iterations, final
    residual -- so callers can decide what to do with a failed solve (nothing in this
    codebase currently checks `converged`, worth knowing if asked).

## `bench_pilot/env.py` -- the Gymnasium environment

Standard Gym API: `reset(seed)` -> `(obs, info)`, `step(action)` -> `(obs, reward,
terminated, truncated, info)`.

**`__init__`** -- loads `assets/scene.xml` once, then does a batch of one-time
bookkeeping: resolves every name it'll need repeatedly (joint addresses, actuator IDs,
body IDs, geom IDs for the fingers and plate) into raw integer indices up front. This is a
MuJoCo performance idiom -- `model.joint("joint1")` does a string lookup; doing it once in
`__init__` and caching the resulting integer avoids repeating that lookup every single
`step()` call. `_geom_ids_in_body` is a small helper that scans all geoms and keeps the
ones belonging to a given body -- used to find every collision geom belonging to each
finger (since each finger has 6 separate collision geoms: the main mesh + 5 fingertip
pads).

`action_space`/`observation_space` are both an 8-vector `Box`: 7 joint angles (bounded by
each joint's real range) + 1 gripper width (bounded by `[0, max_width]`). Observation and
action space being the same shape/bounds here is a direct consequence of the task
definition in CLAUDE.md ("action = 7 absolute joint position targets... state = 7 joint
positions + gripper width").

**`_get_obs`** -- reads the 7 arm joint angles plus `width = finger1 + finger2` (both
fingers move symmetrically from the tendon coupling, so summing their individual
positions gives total opening).

**`reset`**:
- `mj_resetDataKeyframe(... , 0)` then `mj_forward` -- loads the "home" keyframe and
  recomputes all derived quantities (this is also where the "missing `mj_forward` after
  reset" bug you fixed lived -- without it, `xpos`/camera positions are stale from before
  the reset and you get degenerate all-sky renders).
- Caches `_home_qpos`/`_home_hand_pos` the *first* time only (`if self._home_qpos is
  None`) -- these are fixed reference values used later by `_check_success`'s "did the arm
  return home" check.
- Randomizes the plate's starting (x, y) within +/-3cm and yaw within +/-15 degrees using
  `self.np_random` (Gym's seeded RNG -- this is what makes `reset(seed=42)` reproducible,
  verified by `test_env.py::test_reset_is_reproducible_for_a_given_seed`).
- `plate_pos[2] = 0.0572` -- directly sets the resting height instead of dropping it from
  above and waiting, with a comment explaining why: A2 found free-fall settling takes much
  longer than just placing it at its known resting height and running a few settle steps
  to resolve any residual contact penetration.
- `plate_quat` built from a half-angle (`cos(dyaw/2), 0, 0, sin(dyaw/2)` -- the standard
  quaternion-from-axis-angle formula for a pure yaw rotation about world z).

**`step`**:
- Clips the action into bounds, splits it into `arm_targets` (7) and `width_target` (1).
- `self.data.ctrl[self._arm_actuator_ids] = arm_targets` -- directly writes the 7 PD
  setpoints described above.
- `finger_target = width_target/2` then rescaled by `* 255 / self._finger_max` --
  converts a physical gripper-width command into the gripper actuator's native 0-255
  command range (the same 255-scale from `panda.xml`'s `actuator8`).
- `for _ in range(N_SUBSTEPS): mj_step(...)` -- the physics-substep loop described above.
- `reward = 1.0 if terminated else 0.0` -- a sparse terminal reward; this is a placeholder
  since nothing in this project currently trains an RL policy against it (the expert is
  scripted, not learned), but it fills out the Gym contract correctly for any future
  learning code.

**`_check_success`** -- five independent conditions, all must hold:
1. Plate (x,y) within `SUCCESS_POS_TOL_M` of the reader nest site
2. Plate yaw within `SUCCESS_YAW_TOL_DEG` of 0 -- checked against **both** 0 degrees and
   180 degrees (`min` of the two angle diffs), because a rectangular plate looks identical
   rotated 180 degrees, so that shouldn't count as a failure
3. Gripper open beyond `GRIPPER_OPEN_FRACTION` of max width
4. Plate not currently touching either finger (`_plate_touching_gripper`)
5. Arm hand back within `HOME_POS_TOL_M` of its home position

**`_plate_touching_gripper`** -- iterates MuJoCo's live contact list (`data.contact[i]`
for `i in range(data.ncon)`), and for each active contact checks whether one side is the
plate's geom and the other is one of the finger geoms. This is doing real contact
introspection, not a distance heuristic.

**`render`** -- lazily constructs a `mujoco.Renderer` only if `render_images=True` was
requested (most of the time it isn't, per the FPS finding), and returns a dict of
camera-name -> RGB array for each camera in `CAMERAS`.

## `bench_pilot/expert.py` -- the scripted pick-and-place controller

This is the most heavily iterated file, and its own module docstring is effectively a
design-rationale document -- worth rereading carefully since it directly explains the four
hard-won lessons (gravity-sag correction via Cartesian tracking rather than re-solving IK;
live-tracking the plate pre-grasp vs. freezing it at grasp time; held-vs-continuous
targets to avoid jitter shaking a marginal grip loose; staging big moves into smaller
waypoints).

- `PHASES` -- a list of `(name, step_budget, gripper_width_fraction)` tuples; this *is*
  the robot's whole task plan, as a finite state machine. Reading down the list is
  literally reading the task: approach the plate from three descending heights, close the
  gripper, lift, reorient, transit across the workspace in three stages, descend onto the
  reader in three stages, release, retract, then a 4-phase reactive "push correction"
  sequence, then return home. Total steps (516) vs `MAX_EPISODE_STEPS=600` in config --
  there's slack but not a lot.

- `_down_facing_quat(yaw)` -- builds a rotation matrix by hand from three basis vectors
  (`y_axis` rotated by `yaw` in the horizontal plane, `z_axis` pointing straight down,
  `x_axis` as their cross product) and converts it to a quaternion via `mju_mat2Quat`.
  This is how the expert keeps the gripper's opening axis aligned with the plate's short
  axis regardless of the plate's randomized starting yaw.

- `_LIVE_TRACKED_PHASES` -- the 4 pre-grasp approach phases that get continuous IK
  re-solving every step (`_continuous_corrected_target`); everything else uses
  `_held_target` (solve once per phase, cache, use for every step of that phase).

- `_live_plate_target` -- reads the plate's *current* pose every call (not a cached
  pose), used only pre-grasp, exactly because the docstring's point 2 found that chasing a
  stale target makes the descending gripper's disturbance of the plate worse.

- `_capture_grasp_and_build_static_targets` -- called once, the instant `close_gripper`
  begins. Freezes the plate's pose at that moment and pre-computes every subsequent
  waypoint (lift, reorient, three transit waypoints via linear interpolation between the
  post-reorient position and the above-reader position, three descent waypoints onto the
  reader) as fixed Cartesian targets, stored in `self._static_targets`.

- `_capture_push_targets` -- the reactive correction step. After release, it reads the
  plate's *actual* resting (x,y), compares to the target, and only plans a push if the
  error is in a "fixable by a simple straight push" range (`PUSH_SKIP_BELOW_M` = already
  close enough, don't disturb it; `PUSH_SKIP_ABOVE_M` = a miss this big is probably a
  different failure mode a push won't fix). When it does push, it computes
  `push_start_xy` (behind the plate, offset by its half-diagonal plus a small gap) and
  `push_end_xy` (past the target by a small overshoot, to counter friction/slip), both
  along the straight-line direction from current position to target.

- `_continuous_corrected_target` -- implements the integral-style Cartesian correction
  from docstring point 1: tracks a running `_commanded_pos` that gets nudged by
  `0.3 * (desired - actual)` every step (an integral gain), clamped to +/-8cm so it can
  never wind up into something unreachable, then re-solves IK against that nudged target
  rather than the raw desired position. This is the mechanism that cancels the PD
  actuators' steady-state gravity sag without touching the actuators themselves -- layered
  on top of them, exactly as the docstring frames it.

- `_held_target` -- solves IK once per phase and caches the joint target
  (`self._held_joint_targets[self._phase_idx]`), with exactly one exception: at a fixed
  step (`_MID_PHASE_REFINE_STEP=18`) it takes a single corrective re-solve -- but only if
  the phase has mostly converged already (`residual < 0.025`m). That guard exists because
  of a real, fully-reproducible bug: correcting mid-transit during `descend_reader_30`
  (where ~4cm of real travel was still happening at step 18) jolted the arm into a
  different IK null-space posture and reliably shook the grip loose -- 7/7 affected seeds
  failed at that exact phase and step.

- `act(obs)` -- the per-step dispatch: picks the current phase, routes to
  `return_home`/live-tracked/held logic accordingly, builds the 8-dim action (7 joint
  targets + gripper width), and advances `_phase_step`/`_phase_idx` once the current
  phase's step budget is used up.

- `run_episode` -- the simplest possible glue: `reset` -> `plan` -> loop `act`/`step`
  until done -> return whether it succeeded. This is what both `eval_expert.py` and any
  future `record.py` would call per episode.

## `bench_pilot/record.py` -- the LeRobotDataset v3.0 writer

Added 2026-12-19, A3's last outstanding deliverable. Runs the scripted expert and
writes the result to a LeRobotDataset v3.0 on disk.

- `FEATURES` -- declares the dataset's schema up front:
  `{"action": {"dtype": "float32", "shape": (8,), "names": [...]}, "observation.state":
  {...}}`. Bookkeeping columns (`timestamp`, `frame_index`, `episode_index`, `index`,
  `task_index`) are NOT declared here -- LeRobot's writer manages those automatically.
- `_record_one_episode` -- the key subtlety is frame pairing: `state = obs` is captured
  *before* calling `expert.act`/`env.step`, so `observation.state` for frame *t* is the
  state the action was chosen from, not the state that resulted from it. This is the
  standard imitation-learning convention (state_t, action_t) -> state_{t+1}; easy to
  get backwards by grabbing `obs` after `step()` instead of before.
- Episode outcome handling: `dataset.save_episode()` commits the episode and advances
  the episode counter; `dataset.clear_episode_buffer()` discards it with no side
  effects. A failed episode is always discarded, never saved -- recording demonstration
  data from a failure would teach a learned policy the wrong behavior.
- `record_dataset` -- loops over incrementing seeds, starting at `RECORD_SEED_START`
  (100, chosen to sit after `EXPERT_TRAIN_SEEDS` (0-99) and before `EVAL_SEEDS`
  (10000+) so recorded training data never overlaps either), until it has collected
  `episodes` successes -- not a fixed number of attempts. At 95% expert success this
  wastes only ~1 extra attempt per ~20 requested episodes.
- `dataset.finalize()` at the end -- required for the footer metadata to be written;
  skipping it leaves an unreadable dataset on disk.
- `main()` is a thin CLI wrapper (`--episodes`, `--seed-start`, `--repo-id`, `--root`)
  around `record_dataset`, so the same function is directly callable from tests without
  going through subprocess.

No image features are declared at all (`use_videos=False`), matching
`RECORD_IMAGES_LOCALLY = False` from A2's rendering-FPS finding -- image capture is a
separate replay pass over the recorded actions (A3 deliverable 6, still outstanding,
explicitly lowest-priority per `docs/specs/A3.md`).

---

## `scripts/` -- one-off validation tools, never imported elsewhere

- **`check_env.py`** -- prints Python/MuJoCo/LeRobot/torch versions and CUDA availability;
  the first thing you'd run after setting up a new machine.
- **`bench_render.py`** -- the A1 rendering benchmark. Key detail: `MUJOCO_GL` is read at
  `mujoco` *import* time, so you can't switch backends within one process -- the script
  re-execs itself as a subprocess per backend (`run_worker`), with `MUJOCO_GL` set in that
  subprocess's environment, and parses its stdout for the FPS line.
- **`view_scene.py`** -- loads the real scene, renders every camera to a PNG for visual
  inspection, and runs a basic physics-stability check (steps the sim, prints the plate's
  position/velocity at 1-second intervals, confirms linear velocity settles below
  0.01 m/s rather than jittering forever).
- **`grasp_check.py`** -- an A2-era sanity check, predating the real IK-driven expert:
  manually teleports the plate between the gripper fingers and closes the gripper over
  0.1s, checking for NaNs (simulation blew up) or excessive velocity. The "close fast, not
  slow" comment here is the origin of `close_gripper`'s 15-step-fast budget in
  `expert.py` -- a slow ramp let gravity pull the unsupported plate clear before the
  fingers ever closed.
- **`eval_expert.py`** -- the authoritative gate-check script referenced throughout: runs
  `ScriptedExpert` over all 100 `EXPERT_TRAIN_SEEDS`, reports success count and the
  distribution of final placement distances (min/median/max), and prints a pass/fail line
  against the 95% bar.

## `tests/` -- pytest, 14 tests total

- **`test_config.py`** -- guards against silent drift of locked constants (eval seeds,
  image size, render backends, the image-recording decision) -- these would catch anyone
  accidentally "fixing" a constant without realizing it's a locked decision.
- **`test_scene.py`** -- `model.nq == 16` checks the exact DOF count (7 arm + 2 finger + 7
  free-joint plate qpos = 16) -- a strong regression check, since any accidental
  extra/missing joint changes this number. Also checks the >=90mm gripper opening and
  that the plate settles on the deck without jitter (same physics check as
  `view_scene.py`, but as an assertion).
- **`test_ik.py`** -- two cases: solving IK for the arm's *current* pose should converge
  near-instantly with ~zero error (a sanity check that the solver isn't broken), and
  solving for a perturbed target (+10cm x, -5cm z) should converge and, when you actually
  apply the resulting joint angles and run `mj_forward`, land within 1cm of the real
  target -- i.e., it checks the *physical* outcome, not just that the solver reported
  success.
- **`test_env.py`** -- obs shape, reset reproducibility under a fixed seed (same seed ->
  bit-identical obs), step's return-type contract, and that a no-op "hold home position"
  policy correctly truncates at exactly `MAX_EPISODE_STEPS` without ever reporting success
  (confirms `terminated` and `truncated` are mutually exclusive and the episode length cap
  actually works).
- **`test_record.py`** -- records 2 episodes into a pytest `tmp_path` via
  `record_dataset()`, then reloads with a fresh `LeRobotDataset(...)` and checks
  `num_episodes == 2`, `num_frames == len(dataset)`, and that a sample frame's
  `action`/`observation.state` both have shape `(8,)` -- the actual round-trip
  guarantee A3's spec asked for ("must reload via `LeRobotDataset(...)`").
