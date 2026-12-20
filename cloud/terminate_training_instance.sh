#!/bin/bash
# Matching teardown for cloud/launch_training_instance.sh. Terminates the
# instance saved in cloud/.last_instance (or one passed explicitly), and waits
# until AWS confirms it actually reached the "terminated" state -- not just
# that the API call was accepted.
#
# Usage: cloud/terminate_training_instance.sh [instance-id]
set -euo pipefail

REGION="us-east-1"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
STATE_FILE="${SCRIPT_DIR}/.last_instance"
INSTANCE_ID="${1:-}"

if [[ -z "$INSTANCE_ID" ]]; then
  if [[ ! -f "$STATE_FILE" ]]; then
    echo "No instance ID given and no ${STATE_FILE} found. Usage: $0 [instance-id]" >&2
    exit 1
  fi
  INSTANCE_ID=$(cat "$STATE_FILE")
fi

echo "Terminating ${INSTANCE_ID}..."
aws ec2 terminate-instances --region "$REGION" --instance-ids "$INSTANCE_ID" --output json

echo "Waiting for it to actually reach 'terminated' state..."
aws ec2 wait instance-terminated --region "$REGION" --instance-ids "$INSTANCE_ID"

STATE=$(aws ec2 describe-instances --region "$REGION" --instance-ids "$INSTANCE_ID" \
  --query 'Reservations[0].Instances[0].State.Name' --output text)
echo "Confirmed state: ${STATE}"

if [[ -f "$STATE_FILE" ]] && [[ "$(cat "$STATE_FILE")" == "$INSTANCE_ID" ]]; then
  rm "$STATE_FILE"
fi

echo "Done. Double-check the EC2 console / Billing dashboard shows nothing running."
