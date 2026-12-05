#!/usr/bin/env bash
# Runs ON the EC2 instance (started by the user data from launch_train.sh, which passes
# UME_BUCKET). Needs an instance role with read/write on that bucket.
#   bash scripts/aws/train_spot.sh RUN_NAME [CONFIG]      # NO_SHUTDOWN=1 keeps the box up after
# 1. pulls the data from S3 (same region: free, fast);
# 2. starts scripts/train.py: fresh, or --resume if S3 already has RUN_NAME/ckpt/last.pt
#    (relaunch after a spot reclaim);
# 3. every 2 min syncs runs/train/RUN_NAME (+ its log) to S3, which the Mac pulls for the curve;
# 4. polls the spot interruption notice every 5 s: on notice, SIGTERM → train.py saves
#    ckpt/last.pt and exits → final sync (AWS then terminates the instance);
# 5. when train.py exits for any reason: final sync, then shutdown (terminate, set at launch).
set -uo pipefail
RUN=$1
CONFIG=${2:-configs/train_v1_aws.yaml}
BUCKET=${UME_BUCKET:?set UME_BUCKET=s3://your-bucket}
PY=${PY:-/opt/pytorch/bin/python}
cd "$(dirname "$0")/../.."
export PYTHONPATH=$PWD/src
RUNDIR=runs/train/$RUN
LOG=runs/train_logs/$RUN.log
mkdir -p runs/train_logs
say() { echo "[train_spot $(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }

sync_up() {
  [[ -d $RUNDIR ]] && aws s3 sync "$RUNDIR" "$BUCKET/$RUNDIR" --only-show-errors --exclude "*.tmp"
  aws s3 cp "$LOG" "$BUCKET/$LOG" --only-show-errors
}
imds() {
  local t
  t=$(curl -s -m 2 -X PUT http://169.254.169.254/latest/api/token \
      -H "X-aws-ec2-metadata-token-ttl-seconds: 300")
  curl -s -f -m 2 -H "X-aws-ec2-metadata-token: $t" "http://169.254.169.254/latest/meta-data/$1"
}

say "pulling data"
# The config's top-level `sync:` list (e.g. stage 3: jazz pairs + clean_jazzyt_v1 + real_iphone_v2),
# else the stage-1/2 default list.
DIRS=$("$PY" -c "import sys,yaml; print(' '.join(yaml.safe_load(open(sys.argv[1])).get('sync') or []))" "$CONFIG")
[[ -z $DIRS ]] && DIRS="data/pairs/pairs_moisesdb2_deg1 data/pairs/pairs_rev16 data/clean/clean_moisesdb_v2 data/real_eval/real_iphone_v1 data/pretrained/mert_v1_95m"
for d in $DIRS; do  # MERT: loss.mert or model.mert_cond configs
  aws s3 sync "$BUCKET/$d" "$d" --only-show-errors --exclude "test/*" || say "WARN: sync $d failed"
done
say "data: $(du -sh data | cut -f1)"

if [[ -n ${BENCH:-} ]]; then  # C0: step-time bench configs before training (launch_train.sh BENCH="cfg1 cfg2")
  mkdir -p runs/bench  # not $RUNDIR: train.py refuses an existing run dir (r9_b1_lrrange_v1 first launch)
  for c in $BENCH; do
    say "bench $c"
    "$PY" scripts/bench_step.py --config "$c" --device cuda --batches 16 --precisions bf16 \
      --out "runs/bench/${RUN}_$(basename "$c" .yaml).json" >>"$LOG" 2>&1 || say "WARN: bench $c failed"
  done
  aws s3 sync runs/bench "$BUCKET/runs/bench" --only-show-errors
fi

if aws s3 ls "$BUCKET/$RUNDIR/ckpt/last.pt" >/dev/null 2>&1; then
  aws s3 sync "$BUCKET/$RUNDIR" "$RUNDIR" --only-show-errors
  ARGS=(--config "$CONFIG" --resume "$RUN")
  say "resuming $RUN from S3 checkpoint"
else
  ARGS=(--config "$CONFIG" --name "$RUN")
  say "fresh run $RUN"
fi
[[ -n ${MAX_HOURS:-} ]] && ARGS+=(--max-hours "$MAX_HOURS")  # set by launch_train.sh MAX_HOURS=
[[ -n ${STEPS:-} ]] && ARGS+=(--steps "$STEPS")              # launch_train.sh STEPS= (extend on resume)
[[ -n ${EVAL_EVERY:-} ]] && ARGS+=(--eval-every "$EVAL_EVERY")
say "train.py ${ARGS[*]}"
"$PY" scripts/train.py "${ARGS[@]}" >>"$LOG" 2>&1 &
PID=$!
say "train.py pid $PID ($(imds instance-type) $(imds instance-id))"

last=0
while kill -0 "$PID" 2>/dev/null; do
  if imds spot/instance-action >/dev/null 2>&1; then
    say "spot interruption notice: $(imds spot/instance-action)"
    kill -TERM "$PID"
    wait "$PID"
    say "train.py exited after notice"
    sync_up
    exit 0
  fi
  if (( SECONDS - last >= 120 )); then
    sync_up
    last=$SECONDS
  fi
  sleep 5
done
wait "$PID"
say "train.py exited with code $?"
sync_up
if [[ ${NO_SHUTDOWN:-0} != 1 ]]; then
  say "shutting down"
  aws s3 cp "$LOG" "$BUCKET/$LOG" --only-show-errors
  sudo shutdown -h now
fi
