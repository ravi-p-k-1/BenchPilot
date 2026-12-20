#!/bin/bash
# EC2 user-data: runs automatically, as root, the moment the instance first boots.
# Not meant to be run by hand -- cloud/launch_training_instance.sh passes this as
# --user-data. Everything here is also logged to /var/log/benchpilot-bootstrap.log
# so progress/failures are visible via SSH or the EC2 console's "Get system log"
# even if the instance never finishes booting cleanly.
set -euo pipefail
exec > >(tee -a /var/log/benchpilot-bootstrap.log) 2>&1

REPO_URL="https://github.com/ravi-p-k-1/BenchPilot.git"
REPO_DIR="/opt/benchpilot"

echo "[bootstrap] cloning BenchPilot"
git clone "$REPO_URL" "$REPO_DIR"
cd "$REPO_DIR"

echo "[bootstrap] installing uv"
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="/root/.local/bin:$PATH"

echo "[bootstrap] creating a Python 3.12 venv and installing locked dependencies"
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.lock

echo "[bootstrap] verifying CUDA is actually visible to torch"
python3 -c "
import torch
assert torch.cuda.is_available(), 'CUDA not available on this instance'
print('CUDA OK:', torch.cuda.get_device_name(0))
"

touch /opt/benchpilot/.bootstrap_complete
echo "[bootstrap] done"
