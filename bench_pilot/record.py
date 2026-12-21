"""Runs the scripted expert and writes successful episodes to a LeRobotDataset v3.0.

Only SUCCESSFUL episodes are kept -- a failed episode (the expert missed the task) is
discarded via `clear_episode_buffer()`, not saved, since a failure would teach a
learned policy the wrong thing. Per CLAUDE.md, this is only meant to run now that
scripts/eval_expert.py confirms the expert clears the >=95% gate (it does: 95/100).

Dataset content is state+action by default, no images (RECORD_IMAGES_LOCALLY=False,
A2's rendering finding). Pass --with-images to also capture the `front` camera each
step (via `env.render()`) and add it as `observation.images.front` -- needed for any
real training: ACT's `validate_features()` requires an image or an
`observation.environment_state` feature, and rejects joint-state-only input. That's
not just an API quirk -- our task randomizes the plate's position, so a policy that
can only see its own joint angles has no way to perceive the one thing that varies
between episodes. `--with-images` is slow (A2 measured ~7.6-19 FPS on the real scene
in WSL2 -- a few dozen minutes for ~100 episodes), which is exactly why it is a
separate opt-in pass rather than the default.

Seeds start at RECORD_SEED_START (default 100): right after EXPERT_TRAIN_SEEDS
(0-99, used to tune/gate the expert itself) and far clear of the held-out EVAL_SEEDS
(10000-10049) -- recorded training data must not reuse either range. On a failed
seed, the episode is discarded and the next seed is tried; recording keeps going
until `episodes` successes are collected, not a fixed number of attempts.
"""

import argparse
from pathlib import Path

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from bench_pilot.config import CONTROL_HZ, IMG_H, IMG_W
from bench_pilot.env import BenchPilotEnv
from bench_pilot.expert import ScriptedExpert

TASK = "deck_to_reader_transfer"
STATE_ACTION_NAMES = [f"joint{i}" for i in range(1, 8)] + ["gripper"]
FEATURES = {
    "action": {"dtype": "float32", "shape": (8,), "names": STATE_ACTION_NAMES},
    "observation.state": {"dtype": "float32", "shape": (8,), "names": STATE_ACTION_NAMES},
}
IMAGE_FEATURE = {
    "observation.images.front": {
        "dtype": "image",
        "shape": (IMG_H, IMG_W, 3),
        "names": ["height", "width", "channels"],
        "info": {"is_depth_map": False},
    }
}
# Stored as raw per-frame images, not encoded video: a first timing test (5 episodes
# with video encoding) measured ~92s/episode, dominated by the SVT video encoder
# (`user` time ~4x `real` time -- CPU-bound multi-threaded encoding, not MuJoCo
# rendering). At that rate 100 episodes would take ~2.5 hours. Raw images trade disk
# space (a few GB, fine -- data/ is gitignored and local-only) for speed.

RECORD_SEED_START = 100
DEFAULT_REPO_ID = "benchpilot/deck_to_reader_scripted"
DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "data" / "deck_to_reader_scripted"


def _record_one_episode(
    env: BenchPilotEnv, dataset: LeRobotDataset, seed: int, with_images: bool
) -> bool:
    obs, info = env.reset(seed=seed)
    expert = ScriptedExpert(env)
    expert.plan()

    terminated, truncated = False, False
    while not (terminated or truncated):
        state = obs  # the state the action below was chosen from, not the result of it
        frame = env.render()["front"] if with_images else None
        action = expert.act(obs)
        obs, reward, terminated, truncated, info = env.step(action)

        frame_data = {
            "observation.state": state.astype(np.float32),
            "action": action.astype(np.float32),
            "task": TASK,
        }
        if with_images:
            frame_data["observation.images.front"] = frame
        dataset.add_frame(frame_data)

    if info["success"]:
        dataset.save_episode()
    else:
        dataset.clear_episode_buffer()
    return bool(info["success"])


def record_dataset(
    episodes: int,
    seed_start: int = RECORD_SEED_START,
    repo_id: str = DEFAULT_REPO_ID,
    root: str | Path = DEFAULT_ROOT,
    with_images: bool = False,
) -> LeRobotDataset:
    env = BenchPilotEnv(render_images=with_images)
    features = {**FEATURES, **IMAGE_FEATURE} if with_images else dict(FEATURES)
    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=CONTROL_HZ,
        features=features,
        root=root,
        robot_type="franka_panda",
        use_videos=False,
    )

    recorded, seed = 0, seed_start
    while recorded < episodes:
        if _record_one_episode(env, dataset, seed, with_images):
            recorded += 1
        seed += 1

    dataset.finalize()
    return dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=20, help="successful episodes to record")
    parser.add_argument("--seed-start", type=int, default=RECORD_SEED_START)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument(
        "--with-images", action="store_true", help="also capture the front camera (slow, see module docstring)"
    )
    args = parser.parse_args()

    record_dataset(args.episodes, args.seed_start, args.repo_id, args.root, args.with_images)
    print(f"recorded {args.episodes} successful episodes -> {args.root}")


if __name__ == "__main__":
    main()
