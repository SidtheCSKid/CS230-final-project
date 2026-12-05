#!/usr/bin/env bash
# Runs on the Mac: packages the code, uploads it to S3, and launches a g5.xlarge spot instance
# whose user data runs scripts/aws/train_spot.sh RUN_NAME CONFIG. Also used to relaunch
# after a spot reclaim: same RUN_NAME → train_spot.sh resumes from the S3 checkpoint.
#   bash scripts/aws/launch_train.sh RUN_NAME [CONFIG] [INSTANCE_TYPE]
#   AZ=us-east-2c bash scripts/aws/launch_train.sh ...   # pin the AZ (spot capacity errors)
#   MAX_HOURS=5.8 bash scripts/aws/launch_train.sh ...   # → train.py --max-hours (this process)
#   MARKET=ondemand bash scripts/aws/launch_train.sh ... # on-demand instead of spot (no capacity)
#   STEPS=20000 EVAL_EVERY=1000 ...                    # → train.py --steps / --eval-every (extend a run on resume)
#   BENCH="configs/a.yaml configs/b.yaml" ...         # C0: bench_step.py on these configs before training
#   JOB_SCRIPT=scripts/aws/sonicmaster_job.sh ...      # run this instead of train_spot.sh (non-training jobs)
#   MAX_PRICE=0.60 SAFETY_MIN=150 ...                    # spot price cap; hard power-off after N min
#   Budget-guarded entry point: scripts/aws/guarded_launch.py (checks + records the cost ledger)
# Needs these env vars (no defaults, so nothing account-specific lives in the repo):
#   UME_BUCKET=s3://your-bucket        code, data and run folders
#   UME_KEY_NAME=your-ec2-key-pair     EC2 key pair name
#   UME_SECURITY_GROUP=your-sg-name    security group name
#   UME_INSTANCE_PROFILE=your-profile  instance profile with read/write on the bucket
# and iam:PassRole on that profile for the launching user.
set -euo pipefail
RUN=$1
CONFIG=${2:-configs/train_v1_aws.yaml}
TYPE=${3:-g5.xlarge}
REGION=us-east-2
BUCKET=${UME_BUCKET:?set UME_BUCKET=s3://your-bucket}
AMI=ami-032b37e4db407994d          # DLAMI OSS Nvidia Driver PyTorch 2.7, Ubuntu 22.04 (us-east-2)
cd "$(dirname "$0")/../.."

PKG=$(mktemp -d)/ume_code.tgz
tar czf "$PKG" --exclude __pycache__ src scripts configs pyproject.toml
aws s3 cp "$PKG" "$BUCKET/code/$RUN.tgz" --only-show-errors
echo "code → $BUCKET/code/$RUN.tgz ($(du -h "$PKG" | cut -f1), git $(git rev-parse --short HEAD)$(git diff --quiet || echo ' + uncommitted'))"

# Boot script (root): writes the ubuntu-user start script to a file and runs it. (The first
# version passed a multi-line string to `sudo -i bash -lc`, which joins the lines: nothing ran.)
# Safety net: the instance powers off (→ terminates) after SAFETY_MIN minutes no matter what;
# train.py gets SIGTERM from the shutdown and saves ckpt/last.pt.
SAFETY_MIN=${SAFETY_MIN:-540}
USERDATA=$(cat <<UD
#!/bin/bash
set -x
shutdown -h +$SAFETY_MIN
cat > /home/ubuntu/start_ume.sh <<'EOS'
set -x
mkdir -p ~/ume && cd ~/ume
aws s3 cp $BUCKET/code/$RUN.tgz code.tgz --region $REGION && tar xzf code.tgz
/opt/pytorch/bin/pip install -q soundfile librosa pyyaml matplotlib scipy
UME_BUCKET=$BUCKET MAX_HOURS=${MAX_HOURS:-} STEPS=${STEPS:-} EVAL_EVERY=${EVAL_EVERY:-} BENCH="${BENCH:-}" nohup bash ${JOB_SCRIPT:-scripts/aws/train_spot.sh} $RUN $CONFIG > ~/train_spot_$RUN.out 2>&1 &
EOS
chown ubuntu:ubuntu /home/ubuntu/start_ume.sh
sudo -u ubuntu -H bash -l /home/ubuntu/start_ume.sh
UD
)

PLACE=()
[[ -n ${AZ:-} ]] && PLACE=(--placement "AvailabilityZone=$AZ")
SPOT_OPTS='SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate'
[[ -n ${MAX_PRICE:-} ]] && SPOT_OPTS="MaxPrice=$MAX_PRICE,$SPOT_OPTS"   # USD/h cap (guarded_launch.py)
MKT=(--instance-market-options "MarketType=spot,SpotOptions={$SPOT_OPTS}")
[[ ${MARKET:-spot} == ondemand ]] && MKT=()
aws ec2 run-instances --region "$REGION" --image-id "$AMI" --instance-type "$TYPE" ${PLACE[@]+"${PLACE[@]}"} \
  --key-name "${UME_KEY_NAME:?set UME_KEY_NAME}" --security-groups "${UME_SECURITY_GROUP:?set UME_SECURITY_GROUP}" \
  --iam-instance-profile Name="${UME_INSTANCE_PROFILE:?set UME_INSTANCE_PROFILE}" \
  ${MKT[@]+"${MKT[@]}"} \
  --instance-initiated-shutdown-behavior terminate \
  --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=80,VolumeType=gp3,DeleteOnTermination=true}' \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$RUN},{Key=project,Value=ume}]" \
  --user-data "$USERDATA" \
  --query 'Instances[0].[InstanceId,Placement.AvailabilityZone]' --output text
