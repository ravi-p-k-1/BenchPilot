"""Prints interpreter and key package versions, and whether CUDA is visible."""

import sys


def main() -> None:
    print(f"Python: {sys.version.split()[0]}")

    import mujoco

    print(f"MuJoCo: {mujoco.__version__}")

    import lerobot

    print(f"LeRobot: {lerobot.__version__}")

    import torch

    print(f"torch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")


if __name__ == "__main__":
    main()
