"""Budget-guarded wrapper around scripts/aws/launch_train.sh (session budget in the
ledger, see budget.py: $UME_LEDGER or runs/aws_ledger.json).

Problem: launch_train.sh starts an instance with no budget check and a 9 h safety shutdown.
This wrapper makes every launch bounded and recorded:
  worst case = hours × (price cap + EBS/h); refused if spent + reserved + worst case > budget.
  The instance powers off (→ terminates) after `hours` (SAFETY_MIN), spot max price = cap.
  train.py gets --max-hours a few minutes less, so it saves + syncs before the hard power-off.

  uv run python scripts/aws/guarded_launch.py launch --run NAME --config CFG --hours 1.6 \
      [--ondemand]
  uv run python scripts/aws/guarded_launch.py reconcile     # close finished runs, estimate cost
  uv run python scripts/aws/guarded_launch.py status
Costs are estimates (hours × spot avg / on-demand list price), not the bill.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path

import boto3

sys.path.insert(0, str(Path(__file__).resolve().parent))
from budget import avg_spot_price, load_ledger, now, save_ledger, totals  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
EBS_GB = 80  # launch_train.sh root volume
# g5.xlarge us-east-2 on-demand list price (from the 11-20 runs' cost notes; unverified vs
# pricing API)
ONDEMAND_USD = {"g5.xlarge": 1.006, "g5.2xlarge": 1.212, "g6.xlarge": 0.805,
                "g6e.xlarge": 1.861}  # g6e: instances.vantage.sh 2026-11-23, region not confirmed
SPOT_CAP_USD = {"g5.xlarge": 0.60, "g5.2xlarge": 0.75, "g6.xlarge": 0.50}
MARGIN_MIN = 25  # boot + data sync (~10 min) + final eval + sync before the hard power-off


def ebs_per_h(cfg: dict) -> float:
    return EBS_GB * cfg["ebs_usd_per_gb_month"] / (30 * 24)


def launch(a) -> None:
    ledger = load_ledger()
    cfg = ledger["config"]
    if any(r["run"] == a.run and r["status"] == "running" for r in ledger["runs"]):
        raise SystemExit(f"{a.run} already running")
    if a.steps and any(r["run"] == a.run for r in ledger["runs"]):
        pass  # resume of an earlier run (train_spot.sh resumes from S3 last.pt)
    price = ONDEMAND_USD[a.type] if a.ondemand else SPOT_CAP_USD[a.type]
    worst = a.hours * (price + ebs_per_h(cfg))
    t = totals(ledger)
    print(f"worst case ${worst:.2f} ({a.hours} h × ${price}/h cap); ledger {t}")
    if worst > t["left"]:
        raise SystemExit(f"REFUSED: worst case ${worst:.2f} > ${t['left']:.2f} left")
    if a.dry_run:
        return
    env = dict(os.environ, SAFETY_MIN=str(int(a.hours * 60)),
               MAX_HOURS=f"{a.hours - MARGIN_MIN / 60:.3f}")
    if a.ondemand:
        env["MARKET"] = "ondemand"
    else:
        env["MAX_PRICE"] = f"{price:.3f}"
    if a.az:
        env["AZ"] = a.az
    if a.steps:
        env["STEPS"] = str(a.steps)
    if a.eval_every:
        env["EVAL_EVERY"] = str(a.eval_every)
    if a.job_script:
        env["JOB_SCRIPT"] = a.job_script
    res = subprocess.run(["bash", "scripts/aws/launch_train.sh", a.run, a.config, a.type],
                         cwd=REPO, env=env, capture_output=True, text=True)
    print(res.stdout, res.stderr, sep="\n")
    if res.returncode != 0:
        raise SystemExit("launch failed; nothing recorded")
    iid, az = res.stdout.strip().splitlines()[-1].split()
    ledger["runs"].append({
        "run": a.run, "config": a.config, "instance_id": iid, "instance_type": a.type,
        "az": az, "market": "ondemand" if a.ondemand else "spot", "price_cap": price,
        "launched_at": now().isoformat(), "max_hours": a.hours,
        "worst_case_usd": round(worst, 4), "status": "running", "ended_at": None,
        "cost_usd": None,
    })
    save_ledger(ledger)
    print(json.dumps(totals(ledger)))


def reconcile(_a=None) -> None:
    ledger = load_ledger()
    cfg = ledger["config"]
    ec2 = boto3.client("ec2", region_name=cfg["region"])
    for r in ledger["runs"]:
        if r["status"] != "running":
            continue
        inst = ec2.describe_instances(
            InstanceIds=[r["instance_id"]])["Reservations"][0]["Instances"][0]
        if inst["State"]["Name"] not in ("terminated", "shutting-down", "stopped"):
            continue
        start = dt.datetime.fromisoformat(r["launched_at"])
        end = now()  # upper bound: we reconcile shortly after termination
        hours = min((end - start).total_seconds() / 3600, r["max_hours"])
        if r["market"] == "spot":
            c = dict(cfg, instance_type=r["instance_type"], max_spot_price=r["price_cap"])
            price = avg_spot_price(ec2, c, r["az"], start, end)
        else:
            price = r["price_cap"]
        r.update(ended_at=end.isoformat(), status="done", hours=round(hours, 3),
                 price=round(price, 4), cost_usd=round(hours * (price + ebs_per_h(cfg)), 4))
        print(f"closed {r['run']}: {hours:.2f} h × ${price:.3f} → ${r['cost_usd']:.2f}")
    save_ledger(ledger)
    print(json.dumps(totals(ledger)))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    la = sub.add_parser("launch")
    la.add_argument("--run", required=True)
    la.add_argument("--config", required=True)
    la.add_argument("--hours", type=float, required=True, help="hard instance lifetime")
    la.add_argument("--type", default="g5.xlarge")
    la.add_argument("--ondemand", action="store_true")
    la.add_argument("--az")
    la.add_argument("--steps", type=int, help="train.py --steps (extend a run on resume)")
    la.add_argument("--eval-every", type=int, help="train.py --eval-every")
    la.add_argument("--job-script", help="run this on the instance instead of train_spot.sh")
    la.add_argument("--dry-run", action="store_true")
    sub.add_parser("reconcile")
    sub.add_parser("status")
    a = p.parse_args()
    if a.cmd == "launch":
        launch(a)
    elif a.cmd == "reconcile":
        reconcile()
    else:
        ledger = load_ledger()
        print(json.dumps(totals(ledger), indent=2))
        for r in ledger["runs"]:
            print(f"  {r['run']:<30} {r['status']:<8} worst ${r['worst_case_usd']:.2f} "
                  f"cost {r['cost_usd']}")


if __name__ == "__main__":
    main()
