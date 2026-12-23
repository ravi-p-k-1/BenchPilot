import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from bench_pilot.experiment.merge_datasets import merge_datasets
from bench_pilot.record import record_dataset


def test_merge_combines_episodes_and_round_trips_images(tmp_path):
    human_root = tmp_path / "human_src"
    scripted_root = tmp_path / "scripted_src"
    record_dataset(episodes=2, seed_start=100, repo_id="benchpilot/test_human", root=human_root, with_images=True)
    record_dataset(episodes=2, seed_start=200, repo_id="benchpilot/test_scripted", root=scripted_root, with_images=True)

    merged_root = tmp_path / "merged"
    merged = merge_datasets(human_root, scripted_root, num_episodes_each=2, repo_id="benchpilot/test_mixed", root=merged_root)
    assert merged.num_episodes == 4

    reloaded = LeRobotDataset(repo_id="benchpilot/test_mixed", root=merged_root)
    assert reloaded.num_episodes == 4

    human = LeRobotDataset("benchpilot/test_human", root=human_root)
    source_item = human.get_raw_item(0)
    merged_item = reloaded.get_raw_item(0)
    assert np.array_equal(
        source_item["observation.images.front"].numpy(), merged_item["observation.images.front"].numpy()
    )
    assert np.allclose(source_item["observation.state"].numpy(), merged_item["observation.state"].numpy())
