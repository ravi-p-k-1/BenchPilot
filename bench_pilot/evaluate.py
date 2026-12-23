"""Evaluates a trained checkpoint against the 50 held-out EVAL_SEEDS.

Runs on the laptop CPU, not the EC2 instance -- no GPU needed for inference at this
scale (A1's known issue, still unresolved: torch.cuda.is_available() is False
locally, since the installed cu130 torch build needs a newer driver than this
machine has; irrelevant here since we're not training). Saves a handful of eval
episodes as videos (`render_images=True` is fine for a one-time ~50-episode batch
despite A2's ~7.6-19 FPS finding, since nothing here needs to be real-time).

Loads the checkpoint's own saved pre/post-processor (the normalizer fit on the
TRAINING dataset's stats, saved alongside the model weights) rather than
recomputing normalization stats here -- using different stats than training would
silently produce wrong-scale inputs/outputs.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

from bench_pilot.config import CONTROL_HZ, EVAL_SEEDS
from bench_pilot.env import BenchPilotEnv
from bench_pilot.record import TASK

DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parent.parent / "checkpoints" / "act_scripted_20" / "003000" / "pretrained_model"
)
DEFAULT_VIDEO_DIR = Path(__file__).resolve().parent.parent / "outputs" / "eval_videos"
DEFAULT_NUM_VIDEOS = 3


def load_policy(checkpoint_dir: Path, device: str = "cpu"):
    policy = ACTPolicy.from_pretrained(checkpoint_dir)
    policy.to(device)
    policy.eval()
    # The pre/post-processor pipelines are saved with whatever device trained the
    # checkpoint (the EC2 instance's cuda) baked into their device_processor step --
    # override it to match wherever we're actually running inference.
    device_override = {"device_processor": {"device": device}}
    preprocessor, postprocessor = make_pre_post_processors(
        policy.config,
        pretrained_path=checkpoint_dir,
        preprocessor_overrides=device_override,
        postprocessor_overrides=device_override,
    )
    return policy, preprocessor, postprocessor


def _obs_to_batch(state: np.ndarray, frame: np.ndarray, device: str) -> dict:
    state_t = torch.from_numpy(state).float().unsqueeze(0).to(device)
    img_t = torch.from_numpy(frame).float().permute(2, 0, 1).unsqueeze(0).to(device) / 255.0
    return {
        "observation.state": state_t,
        "observation.images.front": img_t,
        "task": [TASK],
    }


def run_episode(env: BenchPilotEnv, policy, preprocessor, postprocessor, seed: int, device: str, frames: list | None) -> tuple[bool, int]:
    obs, info = env.reset(seed=seed)
    policy.reset()

    terminated, truncated = False, False
    while not (terminated or truncated):
        frame = env.render()["front"]
        if frames is not None:
            frames.append(frame)

        batch = preprocessor(_obs_to_batch(obs, frame, device))
        with torch.inference_mode():
            action = policy.select_action(batch)
        action = postprocessor(action)
        action_np = action.to("cpu").numpy().squeeze(0)

        obs, reward, terminated, truncated, info = env.step(action_np)

    return bool(info["success"]), env._steps


def _write_video(frames: list[np.ndarray], path: Path, fps: int) -> None:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for frame in frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()


def evaluate(
    checkpoint_dir: Path = DEFAULT_CHECKPOINT,
    seeds: list[int] = EVAL_SEEDS,
    device: str = "cpu",
    num_videos: int = DEFAULT_NUM_VIDEOS,
    video_dir: Path | None = DEFAULT_VIDEO_DIR,
) -> float:
    policy, preprocessor, postprocessor = load_policy(checkpoint_dir, device)
    env = BenchPilotEnv(render_images=True)

    successes = 0
    success_steps = []
    for i, seed in enumerate(seeds):
        save_video = video_dir is not None and i < num_videos
        frames = [] if save_video else None

        success, steps = run_episode(env, policy, preprocessor, postprocessor, seed, device, frames)
        successes += int(success)
        if success:
            success_steps.append(steps)
        print(f"seed {seed}: {'SUCCESS' if success else 'fail'}")

        if save_video:
            _write_video(frames, video_dir / f"eval_seed_{seed}.mp4", fps=env.metadata.get("render_fps", 30))

    rate = successes / len(seeds)
    print(f"\nsuccess rate: {successes}/{len(seeds)} = {rate:.1%}")
    if success_steps:
        mean_time_s = (sum(success_steps) / len(success_steps)) / CONTROL_HZ
        print(f"mean time-to-success: {mean_time_s:.2f}s ({sum(success_steps) / len(success_steps):.1f} steps)")
    return rate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-videos", type=int, default=DEFAULT_NUM_VIDEOS)
    parser.add_argument("--video-dir", default=str(DEFAULT_VIDEO_DIR))
    parser.add_argument(
        "--num-seeds", type=int, default=len(EVAL_SEEDS), help="evaluate only the first N of EVAL_SEEDS (smoke checks)"
    )
    args = parser.parse_args()

    seeds = EVAL_SEEDS[: args.num_seeds]
    evaluate(Path(args.checkpoint), seeds, args.device, args.num_videos, Path(args.video_dir))


if __name__ == "__main__":
    main()
