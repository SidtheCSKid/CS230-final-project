#!/usr/bin/env bash
# Runs on the Mac: mirrors an AWS run folder from S3 into runs/train/ every 60 s, so
# scripts/serve_runs.py (port 8770) shows the live curve.
#   bash scripts/aws/pull_run.sh RUN_NAME [INTERVAL_S]
# Skips checkpoints except ckpt/last.pt (weights per eval stay on S3). Stops when the run log
# says the instance shut down or was interrupted.
set -uo pipefail
RUN=$1
EVERY=${2:-60}
BUCKET=${UME_BUCKET:?set UME_BUCKET=s3://your-bucket}
cd "$(dirname "$0")/../.."
mkdir -p runs/train_logs
cost_json() {  # running spot cost of the instance tagged Name=RUN → cost.json (shown by the monitor)
  aws ec2 describe-instances --region us-east-2 --filters "Name=tag:Name,Values=$RUN" \
    --query 'Reservations[].Instances[].[LaunchTime,Placement.AvailabilityZone,InstanceType,State.Name]' \
    --output text 2>/dev/null | python3 -c '
import sys, json, subprocess, time, datetime as dt
usd = 0.0; rate = None; live = False
for line in sys.stdin:
    launch, az, typ, state = line.split()
    t0 = dt.datetime.fromisoformat(launch.replace("Z", "+00:00")).timestamp()
    rate = float(subprocess.run(["aws", "ec2", "describe-spot-price-history", "--region", "us-east-2",
        "--instance-types", typ, "--availability-zone", az, "--product-descriptions", "Linux/UNIX",
        "--max-items", "1", "--query", "SpotPriceHistory[0].SpotPrice", "--output", "text"],
        capture_output=True, text=True).stdout.split()[0])
    live = live or state in ("pending", "running")
    usd += rate * (time.time() - t0) / 3600 if state in ("pending", "running") else 0.0
if rate is not None:
    print(json.dumps({"usd": round(usd, 4), "rate_usd_h": rate, "updated": time.time(), "final": not live}))
' > "runs/train/$RUN/cost.json.new" && [[ -s "runs/train/$RUN/cost.json.new" ]] \
    && mv "runs/train/$RUN/cost.json.new" "runs/train/$RUN/cost.json" || rm -f "runs/train/$RUN/cost.json.new"
}
while true; do
  aws s3 sync "$BUCKET/runs/train/$RUN" "runs/train/$RUN" --only-show-errors \
    --exclude "ckpt/step_*" --exclude "*.tmp"
  aws s3 cp "$BUCKET/runs/train_logs/$RUN.log" "runs/train_logs/$RUN.log" --only-show-errors \
    2>/dev/null
  [[ -d runs/train/$RUN ]] && cost_json
  if grep -qE "shutting down|exited after notice" "runs/train_logs/$RUN.log" 2>/dev/null; then
    echo "$(date +%H:%M:%S) run ended: $(tail -1 "runs/train_logs/$RUN.log")"
    break
  fi
  sleep "$EVERY"
done
