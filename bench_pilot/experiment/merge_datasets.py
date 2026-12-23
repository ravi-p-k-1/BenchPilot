"""Builds a new LeRobotDataset by copying episode slices from two existing
datasets, for A6's "mixed" conditions (PLAN.md's experiment matrix wants
human+scripted combined training data, not just each alone).

Copies frame-by-frame via get_raw_item()/add_frame() rather than touching the
underlying parquet files directly -- simpler and dataset-size-independent
(episode boundaries/feature schema stay whatever LeRobotDataset itself
decides). One wrinkle: get_raw_item() returns images already converted to a
CHW float32/255 tensor (the library's own "load as tensor" step, done even
with no augmentation transforms applied), not the HWC uint8 numpy array
add_frame()/record.py expect -- converted back below, the exact inverse of
evaluate.py's own uint8->float32 conversion when feeding a policy.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from bench_pilot.config import CONTROL_HZ
from bench_pilot.record import FEATURES, IMAGE_FEATURE, TASK

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
DEFAULT_HUMAN_ROOT = DATA_DIR / "deck_to_reader_human"
DEFAULT_SCRIPTED_ROOT = DATA_DIR / "deck_to_reader_scripted_full"


def _frame_from_raw_item(item: dict) -> dict:
    img_chw_float = item["observation.images.front"]
    img_hwc_uint8 = (img_chw_float.permute(1, 2, 0) * 255.0).round().to(torch.uint8).numpy()
    return {
        "observation.state": item["observation.state"].numpy().astype(np.float32),
        "action": item["action"].numpy().astype(np.float32),
        "observation.images.front": img_hwc_uint8,
        "task": TASK,
    }


def _copy_episodes(source: LeRobotDataset, num_episodes: int, dest: LeRobotDataset) -> None:
    for ep in range(num_episodes):
        meta = source.meta.episodes[ep]
        start, end = meta["dataset_from_index"], meta["dataset_to_index"]
        for idx in range(start, end):
            dest.add_frame(_frame_from_raw_item(source.get_raw_item(idx)))
        dest.save_episode()


def merge_datasets(
    human_root: Path,
    scripted_root: Path,
    num_episodes_each: int,
    repo_id: str,
    root: Path,
) -> LeRobotDataset:
    """Combines the first `num_episodes_each` episodes of the human dataset with
    the first `num_episodes_each` episodes of the scripted dataset into one new
    dataset at `root`."""
    human = LeRobotDataset("benchpilot/deck_to_reader_human", root=human_root)
    scripted = LeRobotDataset("benchpilot/deck_to_reader_scripted_full", root=scripted_root)

    dest = LeRobotDataset.create(
        repo_id=repo_id,
        fps=CONTROL_HZ,
        features={**FEATURES, **IMAGE_FEATURE},
        root=root,
        robot_type="franka_panda",
        use_videos=False,
    )
    _copy_episodes(human, num_episodes_each, dest)
    _copy_episodes(scripted, num_episodes_each, dest)
    dest.finalize()
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--episodes-each", type=int, required=True, choices=[25, 50],
        help="episodes to take from each source (A6's mixed-25+25 / mixed-50+50)",
    )
    parser.add_argument("--human-root", default=str(DEFAULT_HUMAN_ROOT))
    parser.add_argument("--scripted-root", default=str(DEFAULT_SCRIPTED_ROOT))
    parser.add_argument("--repo-id", default=None)
    parser.add_argument("--root", default=None)
    args = parser.parse_args()

    n = args.episodes_each
    repo_id = args.repo_id or f"benchpilot/mixed_{n}_{n}"
    root = Path(args.root) if args.root else DATA_DIR / f"mixed_{n}_{n}"

    dataset = merge_datasets(Path(args.human_root), Path(args.scripted_root), n, repo_id, root)
    print(f"merged {dataset.num_episodes} episodes ({dataset.num_frames} frames) -> {root}")


if __name__ == "__main__":
    main()
