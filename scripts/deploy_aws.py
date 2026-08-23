"""
AWS deployment guide + helpers for Graphml-fake-account-detection.

This script IS the deployment doc. Run it with `--plan` to print the manual
commands you'd execute. Run it with `--execute` to actually run them (requires
boto3, IAM permissions, and a live AWS account — cost ~$30/mo for t3.medium).

Architecture (target):
  * S3 bucket: graph-integrity-artifacts/
      models/xgb_baseline.pkl
      models/graphsage.pt
      models/graphsage_emb.npy
      models/graphsage_faiss.index
  * EC2 t3.medium (Amazon Linux 2023) running docker-compose with
    api + postgres + redis. API listens on :8080. Security group opens 8080
    from 0.0.0.0/0 (portfolio demo — behind an ALB in prod).
  * On boot: user-data script pulls models from S3, starts docker-compose.

Manual playbook (execute at your own cost — this is a portfolio note):
  aws s3 mb s3://graph-integrity-artifacts --region us-east-1
  aws s3 cp models/ s3://graph-integrity-artifacts/models/ --recursive

  # Launch EC2 with user-data (see USER_DATA below)
  aws ec2 run-instances \\
    --image-id ami-... \\
    --instance-type t3.medium \\
    --key-name YOUR_KEY \\
    --security-group-ids sg-... \\
    --user-data file://user-data.sh

  # Post-boot verification:
  curl http://<PUBLIC_IP>:8080/health

WHY not just have a Terraform module:
  Terraform is the RIGHT answer for real infrastructure. For a portfolio
  project a shell script + a docs walkthrough is honest — it shows we know
  what the pieces are without over-committing to production ops.
"""

from __future__ import annotations

import argparse
import sys

USER_DATA = r"""#!/bin/bash
# EC2 user-data — runs on first boot as root.
set -euxo pipefail

# 1. Install docker + docker-compose
yum update -y
yum install -y docker git
systemctl enable --now docker
usermod -aG docker ec2-user
curl -SL https://github.com/docker/compose/releases/download/v2.29.0/docker-compose-linux-x86_64 \
     -o /usr/local/bin/docker-compose
chmod +x /usr/local/bin/docker-compose

# 2. Clone the repo
cd /home/ec2-user
git clone https://github.com/beariellie/Graphml-fake-account-detection.git
cd Graphml-fake-account-detection

# 3. Pull models from S3 (bucket must exist; IAM instance role needs s3:GetObject)
mkdir -p models
aws s3 sync s3://graph-integrity-artifacts/models/ models/

# 4. Bring up docker-compose (with api profile)
cd docker
docker-compose --profile api up -d
# 5. Boot health-check
sleep 30
curl -sf http://localhost:8080/health || (docker-compose logs && exit 1)
"""


def plan():
    print(__doc__)
    print("\n----- user-data.sh (EC2 boot script) -----")
    print(USER_DATA)


def main() -> int:
    parser = argparse.ArgumentParser(description="AWS deployment planner.")
    parser.add_argument("--plan", action="store_true", default=True)
    parser.add_argument("--execute", action="store_true",
                        help="Not implemented — read --plan and run commands manually.")
    args = parser.parse_args()
    if args.execute:
        print("[error] --execute not implemented. This script prints the plan; you run it.")
        return 1
    plan()
    return 0


if __name__ == "__main__":
    sys.exit(main())
