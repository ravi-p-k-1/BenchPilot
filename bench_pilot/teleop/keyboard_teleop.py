"""Keyboard teleop: drive the Panda arm live to record human demonstrations of
deck_to_reader_transfer, in the exact same LeRobotDataset v3.0 schema
record.py's scripted episodes use (so A6 can combine/compare the two).

Must be run directly by a human in their own terminal (not through an automated
tool) -- there's a real window to look at and real keys to press, same as
scripts/teleop_window_check.py.

Each episode starts idle (scene visible, nothing stepping or recording, step
budget not ticking) so there's a moment to get oriented before committing --
press Enter when ready. Enter means something different depending on state,
same as a lot of games use one confirm key for "start"/"continue":

Controls:
  Enter      WHILE IDLE: start the episode (recording begins now).
             WHILE ACTIVE: end episode -- saves ONLY if the task is actually
             complete (same success check env.py uses); otherwise prints why
             it didn't save and keeps the episode going.
  W/S        hand forward/back               } only do anything
  A/D        hand left/right                 } once the episode
  R/F        hand up/down                    } is active (after
  Q/E        rotate wrist yaw                } Enter has started it)
  Space      toggle gripper open/closed      }
  Backspace  (while active) discard the current episode and retry the SAME
             seed (a botched attempt doesn't cost a random-placement variant)
  Esc        quit, any time

Rendering: one render per control step, from the scene's own `front` camera
(the same one record.py captures for scripted data) -- displayed live in the
window AND captured for the dataset from the same draw call, not rendered
twice. The live window is larger than the recorded frame (800x600 vs the
240x320 IMG_H/IMG_W other episodes use) for visibility; the captured frame is
downsized to match before it's added to the dataset, so image size matches
the rest of the project exactly.

Step sizes, seed range: see TELEOP_* in config.py -- first-guess defaults,
tune by feel once actually driving it.
"""

from pathlib import Path

import cv2
import glfw
import mujoco
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from bench_pilot.config import (
    CONTROL_HZ,
    GRIPPER_OPEN_FRACTION,
    HOME_POS_TOL_M,
    IMG_H,
    IMG_W,
    MAX_EPISODE_STEPS,
    SUCCESS_POS_TOL_M,
    SUCCESS_YAW_TOL_DEG,
    TELEOP_SEED_START,
    TELEOP_TRANSLATION_STEP_M,
    TELEOP_YAW_STEP_RAD,
)
from bench_pilot.env import BenchPilotEnv, _angle_diff_deg, _yaw_from_quat
from bench_pilot.ik import down_facing_quat, solve_ik
from bench_pilot.record import FEATURES, IMAGE_FEATURE, TASK

STATUS_PRINT_EVERY_N_STEPS = 15  # frequent enough to be useful, not spammy

DEFAULT_REPO_ID = "benchpilot/deck_to_reader_human"
DEFAULT_ROOT = Path(__file__).resolve().parent.parent.parent / "data" / "deck_to_reader_human"
WINDOW_W, WINDOW_H = 800, 600

# held key -> (dx, dy, dz, dyaw) unit direction; scaled by the step sizes below.
_KEY_DIRECTIONS: dict[int, tuple[float, float, float, float]] = {}


def _register_keys() -> None:
    _KEY_DIRECTIONS.update(
        {
            glfw.KEY_W: (1, 0, 0, 0),
            glfw.KEY_S: (-1, 0, 0, 0),
            glfw.KEY_A: (0, -1, 0, 0),
            glfw.KEY_D: (0, 1, 0, 0),
            glfw.KEY_R: (0, 0, 1, 0),
            glfw.KEY_F: (0, 0, -1, 0),
            glfw.KEY_Q: (0, 0, 0, 1),
            glfw.KEY_E: (0, 0, 0, -1),
        }
    )


class KeyboardTeleop:
    def __init__(self) -> None:
        self.env = BenchPilotEnv()  # render_images=False: we render ourselves below
        self.held_keys: set[int] = set()
        self.gripper_open = True
        self.quit = False
        self.save_requested = False
        self.discard_requested = False
        self.active = False  # waiting for Enter to start -- nothing steps/records until then

        if not glfw.init():
            raise RuntimeError("glfw.init() failed -- is WSLg GUI support working?")
        self.window = glfw.create_window(WINDOW_W, WINDOW_H, "BenchPilot teleop", None, None)
        if not self.window:
            glfw.terminate()
            raise RuntimeError("glfw.create_window() failed")
        glfw.make_context_current(self.window)
        glfw.set_key_callback(self.window, self._on_key)

        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self.cam.fixedcamid = self.env.model.camera("front").id
        self.opt = mujoco.MjvOption()
        mujoco.mjv_defaultOption(self.opt)
        self.scene = mujoco.MjvScene(self.env.model, maxgeom=10000)
        self.context = mujoco.MjrContext(self.env.model, mujoco.mjtFontScale.mjFONTSCALE_150)

    def _on_key(self, _window, key: int, _scancode, action: int, _mods) -> None:
        if action == glfw.PRESS:
            self.held_keys.add(key)
            if key == glfw.KEY_ESCAPE:
                self.quit = True
            elif not self.active:
                if key == glfw.KEY_ENTER:
                    self.active = True  # start -- nothing else does anything until this
                    print("Recording...")
            else:
                if key == glfw.KEY_SPACE:
                    self.gripper_open = not self.gripper_open
                elif key == glfw.KEY_ENTER:
                    self.save_requested = True
                elif key == glfw.KEY_BACKSPACE:
                    self.discard_requested = True
        elif action == glfw.RELEASE:
            self.held_keys.discard(key)

    def _render_and_capture(self) -> np.ndarray:
        width, height = glfw.get_framebuffer_size(self.window)
        viewport = mujoco.MjrRect(0, 0, width, height)
        mujoco.mjv_updateScene(
            self.env.model, self.env.data, self.opt, None, self.cam, mujoco.mjtCatBit.mjCAT_ALL, self.scene
        )
        mujoco.mjr_render(viewport, self.scene, self.context)
        rgb = np.empty((height, width, 3), dtype=np.uint8)
        mujoco.mjr_readPixels(rgb, None, viewport, self.context)
        rgb = np.flipud(rgb)  # mjr_readPixels is bottom-up (OpenGL convention)
        glfw.swap_buffers(self.window)
        return rgb

    def _cartesian_delta(self) -> np.ndarray:
        delta = np.zeros(4)  # dx, dy, dz, dyaw
        for key in self.held_keys:
            direction = _KEY_DIRECTIONS.get(key)
            if direction:
                delta += direction
        delta[:3] *= TELEOP_TRANSLATION_STEP_M
        delta[3] *= TELEOP_YAW_STEP_RAD
        return delta

    def _reset_episode(self, seed: int):
        obs, info = self.env.reset(seed=seed)
        target_pos = self.env.data.xpos[self.env._hand_body_id].copy()
        target_yaw = 0.0
        self.gripper_open = True
        return obs, target_pos, target_yaw

    def _print_status(self, step: int, target_yaw: float) -> None:
        """Live feedback on exactly the five conditions env.py's own
        _check_success() checks -- each shown as (value vs threshold) PASS/FAIL,
        not rounded numbers a human has to eyeball against a remembered
        threshold (that ambiguity is what caused a real false-success read
        during testing: 0.01m rounded for display could have been 0.0094
        (pass) or 0.0103 (fail) against the <0.01m threshold -- impossible to
        tell from 2 decimals). The overall SUCCESS line calls
        env._check_success() directly -- ground truth, not a re-derived copy
        of its logic that could silently drift out of sync with it."""
        env = self.env

        def mark(ok: bool) -> str:
            return "PASS" if ok else "FAIL"

        hand_pos = env.data.xpos[env._hand_body_id]
        home_dist = float(np.linalg.norm(hand_pos - env._home_hand_pos))
        home_ok = home_dist < HOME_POS_TOL_M

        plate_pos = env.data.xpos[env._plate_body_id]
        site_pos = env.data.site_xpos[env._reader_site_id]
        plate_dist = float(np.linalg.norm(plate_pos[:2] - site_pos[:2]))
        pos_ok = plate_dist < SUCCESS_POS_TOL_M

        plate_yaw = _yaw_from_quat(env.data.xquat[env._plate_body_id])
        yaw_err = min(_angle_diff_deg(plate_yaw, 0), _angle_diff_deg(plate_yaw, np.pi))
        yaw_ok = yaw_err < SUCCESS_YAW_TOL_DEG

        width = env.data.qpos[env._finger1_qpos_adr] + env.data.qpos[env._finger2_qpos_adr]
        width_frac = width / env._max_width
        gripper_ok = width_frac > GRIPPER_OPEN_FRACTION

        touching = env._plate_touching_gripper()
        not_touching_ok = not touching

        # Pre-grasp alignment -- not one of the 5 success conditions (those are
        # about the END state), but the thing that actually determines whether
        # descending will cleanly straddle the plate or just bump into its edge:
        # the gripper's full opening (92mm) only clears the plate's short axis
        # (85.48mm) by ~3mm per side, so both the horizontal position AND the yaw
        # need to be close before going down. No fabricated PASS/FAIL threshold
        # here (unlike the 5 above) -- the real tolerance depends on exactly how
        # straight your descent is too, so these are just raw numbers to judge by.
        hand_plate_xy = float(np.linalg.norm(hand_pos[:2] - plate_pos[:2]))
        yaw_vs_plate = min(_angle_diff_deg(target_yaw, plate_yaw), _angle_diff_deg(target_yaw, plate_yaw + np.pi))

        print(f"  [step {step}/{MAX_EPISODE_STEPS}]")
        print(f"    hand->plate (xy):  {hand_plate_xy:.4f}m   | hand yaw vs plate: {yaw_vs_plate:.1f} deg off  (line up both before descending to grasp)")
        print(f"    plate->reader:  {plate_dist:.4f}m  (need < {SUCCESS_POS_TOL_M:.4f}m)  {mark(pos_ok)}")
        print(f"    plate yaw off:  {yaw_err:.2f} deg  (need < {SUCCESS_YAW_TOL_DEG} deg)  {mark(yaw_ok)}")
        print(f"    gripper width:  {width_frac:.1%} open  (need > {GRIPPER_OPEN_FRACTION:.0%})  {mark(gripper_ok)}")
        print(f"    plate touching gripper: {touching}  (need False)  {mark(not_touching_ok)}")
        print(f"    hand->home:     {home_dist:.4f}m  (need < {HOME_POS_TOL_M:.4f}m)  {mark(home_ok)}")
        print(f"    SUCCESS: {env._check_success()}")

    def run(self, repo_id: str = DEFAULT_REPO_ID, root: Path = DEFAULT_ROOT) -> None:
        # A teleop session is meant to be run many times over (collecting demos
        # across more than one sitting), unlike record.py's typical one-shot full
        # regeneration -- resume an existing dataset at this path rather than
        # demanding a fresh one every time (LeRobotDataset.create() refuses to run
        # against a path that already exists, by design, as a safety guard).
        root = Path(root)
        if root.exists():
            dataset = LeRobotDataset.resume(repo_id=repo_id, root=root)
            print(f"Resuming existing dataset at {root} ({dataset.num_episodes} episode(s) so far).")
        else:
            dataset = LeRobotDataset.create(
                repo_id=repo_id,
                fps=CONTROL_HZ,
                features={**FEATURES, **IMAGE_FEATURE},
                root=root,
                robot_type="franka_panda",
                use_videos=False,
            )

        seed = TELEOP_SEED_START + dataset.num_episodes
        episodes_saved = 0
        step_in_episode = 0
        obs, target_pos, target_yaw = self._reset_episode(seed)

        print("Teleop running -- click the window to focus it.")
        print("W/S/A/D/R/F move, Q/E rotate, Space gripper, Enter save, Backspace discard, Esc quit.")
        print(f"Press Enter when ready to start episode (seed {seed}).")

        while not glfw.window_should_close(self.window) and not self.quit:
            glfw.poll_events()

            if not self.active:
                self._render_and_capture()  # keeps the live view updating; not recorded
                continue

            dx, dy, dz, dyaw = self._cartesian_delta()
            target_pos = target_pos + np.array([dx, dy, dz])
            target_yaw += dyaw

            desired_quat = down_facing_quat(target_yaw)
            current_q = self.env.data.qpos[self.env._arm_qpos_adr].copy()
            res = solve_ik(self.env.model, self.env.data, target_pos, desired_quat, q_init=current_q, max_iters=20)
            self.env.data.qpos[self.env._arm_qpos_adr] = current_q
            mujoco.mj_forward(self.env.model, self.env.data)

            gripper_width = self.env._max_width if self.gripper_open else 0.0
            action = np.append(res.qpos, gripper_width).astype(np.float32)

            state_before = obs
            frame = self._render_and_capture()
            frame_small = cv2.resize(frame, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)

            obs, reward, terminated, truncated, info = self.env.step(action)
            dataset.add_frame(
                {
                    "observation.state": state_before.astype(np.float32),
                    "observation.images.front": frame_small,
                    "action": action,
                    "task": TASK,
                }
            )
            step_in_episode += 1
            if step_in_episode % STATUS_PRINT_EVERY_N_STEPS == 0:
                self._print_status(step_in_episode, target_yaw)

            episode_ended = False
            if terminated:  # env.py: terminated is exactly info["success"]
                dataset.save_episode()
                episodes_saved += 1
                print(f"Saved episode {episodes_saved} (seed {seed}).")
                seed += 1
                episode_ended = True
            elif truncated:
                dataset.clear_episode_buffer()
                print(f"Timed out without success -- retrying seed {seed}.")
                episode_ended = True
            elif self.save_requested:
                self.save_requested = False
                if info["success"]:
                    dataset.save_episode()
                    episodes_saved += 1
                    print(f"Saved episode {episodes_saved} (seed {seed}).")
                    seed += 1
                    episode_ended = True
                else:
                    print("Not successful yet (plate not placed / gripper not open / arm not home) -- keep going, or Backspace to discard.")
            elif self.discard_requested:
                self.discard_requested = False
                dataset.clear_episode_buffer()
                print(f"Discarded -- retrying seed {seed}.")
                episode_ended = True

            if episode_ended:
                obs, target_pos, target_yaw = self._reset_episode(seed)
                step_in_episode = 0
                self.active = False
                print(f"Press Enter when ready to start episode (seed {seed}).")

        dataset.finalize()
        glfw.terminate()
        print(f"Done. {episodes_saved} episode(s) saved to {root}")


def main() -> None:
    _register_keys()
    KeyboardTeleop().run()


if __name__ == "__main__":
    main()
