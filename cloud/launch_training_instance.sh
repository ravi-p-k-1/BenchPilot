#!/bin/bash
# Launches ONE g6.xlarge Spot GPU instance for A4/A6 training. Does not run
# training itself -- just gets a bootstrapped, GPU-verified box up and running.
# Matching teardown: cloud/terminate_training_instance.sh.
#
# Per cloud/iam/agentguard-dev-benchpilot-policy.json (local-only, gitignored --
# see cloud/iam/README.md), this will ONLY succeed for exactly this instance
# type, in this region, tagged Project=BenchPilot -- anything else is denied by
# AWS itself, not just by this script.
#
# Assumes: a default VPC exists in us-east-1 (true for most accounts unless
# deliberately removed -- if RunInstances fails with "no default VPC", this
# needs an explicit --subnet-id added). An EC2 key pair is optional -- without
# one you can still read bootstrap progress via the EC2 console's "Get system
# log", just not SSH in directly.
#
# Usage: cloud/launch_training_instance.sh [key-pair-name]
set -euo pipefail

REGION="us-east-1"
INSTANCE_TYPE="g6.xlarge"
# Deep Learning OSS Nvidia Driver AMI, GPU, PyTorch 2.11, Ubuntu 24.04 (matches
# our own dev environment). Looked up 2026-12-19 via `aws ec2 describe-images`;
# AMI IDs are region-specific and superseded over time -- re-check before
# relying on this long after that date.
AMI_ID="ami-0ac9f3bdd8b661bad"
INSTANCE_PROFILE_NAME="benchpilot-training-instance-role"
KEY_NAME="${1:-}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
STATE_FILE="${SCRIPT_DIR}/.last_instance"
BOOTSTRAP_SCRIPT="${SCRIPT_DIR}/bootstrap.sh"

echo "Launching one Spot ${INSTANCE_TYPE} in ${REGION} (AMI ${AMI_ID})..."

KEY_ARGS=()
if [[ -n "$KEY_NAME" ]]; then
  KEY_ARGS=(--key-name "$KEY_NAME")
else
  echo "No key pair given -- instance will have no SSH access. Pass one as: $0 <key-name>"
fi

RESULT=$(aws ec2 run-instances \
  --region "$REGION" \
  --image-id "$AMI_ID" \
  --instance-type "$INSTANCE_TYPE" \
  --instance-market-options '{"MarketType":"spot","SpotOptions":{"SpotInstanceType":"one-time"}}' \
  --iam-instance-profile "Name=${INSTANCE_PROFILE_NAME}" \
  --user-data "file://${BOOTSTRAP_SCRIPT}" \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Project,Value=BenchPilot},{Key=Name,Value=benchpilot-training}]" \
  "${KEY_ARGS[@]}" \
  --output json)

INSTANCE_ID=$(echo "$RESULT" | python3 -c "import json,sys; print(json.load(sys.stdin)['Instances'][0]['InstanceId'])")
echo "$INSTANCE_ID" > "$STATE_FILE"

echo "Launched: ${INSTANCE_ID}"
echo "Saved to ${STATE_FILE} for cloud/terminate_training_instance.sh to pick up."
echo "Waiting for it to reach 'running' state..."
aws ec2 wait instance-running --region "$REGION" --instance-ids "$INSTANCE_ID"

PUBLIC_IP=$(aws ec2 describe-instances --region "$REGION" --instance-ids "$INSTANCE_ID" \
  --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
echo "Running. Public IP: ${PUBLIC_IP}"
echo "Bootstrap (cloning the repo, installing deps, checking CUDA) runs automatically now --"
echo "it typically takes a few minutes. Check progress with:"
echo "  ssh ubuntu@${PUBLIC_IP} 'tail -f /var/log/benchpilot-bootstrap.log'"
echo "(no key pair given? use the EC2 console -> this instance -> Actions -> Monitor and"
echo " troubleshoot -> Get system log instead)"
echo ""
echo "Remember: this is now a REAL, BILLABLE instance. Run cloud/terminate_training_instance.sh when done."
