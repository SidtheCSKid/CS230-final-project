"""Budget-guarded AWS spot launcher for training runs.

Problem it solves: AWS bills by the hour, and a forgotten instance keeps billing.
This script makes overspending hard:

1. Every launch has a worst-case cost: max_hours x max spot price (+ EBS).
2. Before launching, it checks spent + reserved + new worst case <= budget.
   If not, it refuses.
3. The instance shuts itself down after max_hours (`shutdown -h +N` in
   user-data), and shutdown is set to *terminate*, so nothing lingers.
4. The spot max price caps the hourly rate, so price spikes can't overspend.
5. A JSON ledger records every launch and its final cost. Path: $UME_LEDGER, default
   runs/aws_ledger.json (gitignored).

Cost after a run = (end - launch) x average spot price over that window.
This is an estimate, not the AWS bill. Check Billing for the real number.

Usage:
  uv run python scripts/aws/budget.py status
  uv run python scripts/aws/budget.py launch --run NAME --hours 2 --script run.sh
  uv run python scripts/aws/budget.py reconcile
  uv run python scripts/aws/budget.py kill --run NAME
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

import boto3

REPO = Path(__file__).resolve().parents[2]
LEDGER = Path(os.environ.get("UME_LEDGER") or REPO / "runs" / "aws_ledger.json")

DEFAULTS = {
    "budget_usd": 15.0,
    "region": "us-east-2",
    "instance_type": "g5.xlarge",
    "max_spot_price": 0.60,  # USD/h cap; spot was ~0.53 on 2026-11-20
    "ebs_gb": 100,
    "ebs_usd_per_gb_month": 0.08,  # gp3 list price, us-east-2 (from memory; verify)
    "tag_key": "ume-run",
}


def now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def load_ledger(path: Path = LEDGER) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {"config": dict(DEFAULTS), "runs": []}


def save_ledger(ledger: dict, path: Path = LEDGER) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ledger, indent=2, default=str) + "\n")


def ebs_usd_per_hour(cfg: dict) -> float:
    return cfg["ebs_gb"] * cfg["ebs_usd_per_gb_month"] / (30 * 24)


def worst_case(cfg: dict, hours: float) -> float:
    return hours * (cfg["max_spot_price"] + ebs_usd_per_hour(cfg))


def totals(ledger: dict) -> dict:
    spent = sum(r["cost_usd"] for r in ledger["runs"] if r["status"] == "done")
    reserved = sum(r["worst_case_usd"] for r in ledger["runs"] if r["status"] == "running")
    budget = ledger["config"]["budget_usd"]
    return {
        "budget": budget,
        "spent": round(spent, 4),
        "reserved": round(reserved, 4),
        "left": round(budget - spent - reserved, 4),
    }


def check_affordable(ledger: dict, hours: float) -> tuple[bool, float, dict]:
    cost = worst_case(ledger["config"], hours)
    t = totals(ledger)
    return cost <= t["left"], cost, t


def user_data(script: str, max_hours: float) -> str:
    minutes = max(1, int(max_hours * 60))
    # Hard kill first, so it fires even if the training script hangs or fails.
    return f"""#!/bin/bash
shutdown -h +{minutes}
cat > /root/ume_run.sh <<'UME_EOF'
{script}
UME_EOF
chmod +x /root/ume_run.sh
(/root/ume_run.sh > /root/ume_run.log 2>&1; shutdown -h now) &
"""


def launch(ledger: dict, run: str, hours: float, script: str, ami: str, key_name: str | None,
           subnet: str | None, sg: str | None, iam_profile: str | None, ec2=None) -> dict:
    if any(r["run"] == run for r in ledger["runs"]):
        raise SystemExit(f"run name {run!r} already in ledger")
    ok, cost, t = check_affordable(ledger, hours)
    if not ok:
        raise SystemExit(f"REFUSED: worst case ${cost:.2f} > ${t['left']:.2f} left ({t})")
    cfg = ledger["config"]
    ec2 = ec2 or boto3.client("ec2", region_name=cfg["region"])
    params = dict(
        ImageId=ami,
        InstanceType=cfg["instance_type"],
        MinCount=1,
        MaxCount=1,
        InstanceInitiatedShutdownBehavior="terminate",
        InstanceMarketOptions={
            "MarketType": "spot",
            "SpotOptions": {
                "MaxPrice": f"{cfg['max_spot_price']:.3f}",
                "SpotInstanceType": "one-time",
                "InstanceInterruptionBehavior": "terminate",
            },
        },
        BlockDeviceMappings=[{
            "DeviceName": "/dev/sda1",
            "Ebs": {"VolumeSize": cfg["ebs_gb"], "VolumeType": "gp3",
                    "DeleteOnTermination": True},
        }],
        # boto3 base64-encodes UserData itself; encoding here would double-encode it.
        UserData=user_data(script, hours),
        TagSpecifications=[{
            "ResourceType": "instance",
            "Tags": [{"Key": cfg["tag_key"], "Value": run}, {"Key": "Name", "Value": run}],
        }],
    )
    if key_name:
        params["KeyName"] = key_name
    if subnet:
        params["SubnetId"] = subnet
    if sg:
        params["SecurityGroupIds"] = [sg]
    if iam_profile:
        params["IamInstanceProfile"] = {"Name": iam_profile}
    resp = ec2.run_instances(**params)
    inst = resp["Instances"][0]
    entry = {
        "run": run,
        "instance_id": inst["InstanceId"],
        "launched_at": now().isoformat(),
        "max_hours": hours,
        "worst_case_usd": round(cost, 4),
        "status": "running",
        "ended_at": None,
        "cost_usd": None,
    }
    ledger["runs"].append(entry)
    save_ledger(ledger)
    return entry


def avg_spot_price(ec2, cfg: dict, az: str | None, start: dt.datetime, end: dt.datetime) -> float:
    kw = dict(InstanceTypes=[cfg["instance_type"]], ProductDescriptions=["Linux/UNIX"],
              StartTime=start, EndTime=end)
    if az:
        kw["AvailabilityZone"] = az
    prices = [float(p["SpotPrice"]) for p in ec2.describe_spot_price_history(**kw)
              .get("SpotPriceHistory", [])]
    # No history -> assume the cap (conservative).
    return sum(prices) / len(prices) if prices else cfg["max_spot_price"]


def reconcile(ledger: dict, ec2=None) -> list[dict]:
    """Close out runs whose instance has terminated; record estimated cost."""
    cfg = ledger["config"]
    ec2 = ec2 or boto3.client("ec2", region_name=cfg["region"])
    changed = []
    for r in ledger["runs"]:
        if r["status"] != "running":
            continue
        desc = ec2.describe_instances(InstanceIds=[r["instance_id"]])
        inst = desc["Reservations"][0]["Instances"][0]
        state = inst["State"]["Name"]
        start = dt.datetime.fromisoformat(r["launched_at"])
        if state in ("terminated", "shutting-down", "stopped"):
            end = now()  # upper bound; AWS doesn't expose terminate time directly
            hours = min((end - start).total_seconds() / 3600, r["max_hours"])
            az = inst.get("Placement", {}).get("AvailabilityZone")
            price = avg_spot_price(ec2, cfg, az, start, end)
            r["cost_usd"] = round(hours * (price + ebs_usd_per_hour(cfg)), 4)
            r["ended_at"] = end.isoformat()
            r["status"] = "done"
            changed.append(r)
    save_ledger(ledger)
    return changed


def kill(ledger: dict, run: str, ec2=None) -> None:
    cfg = ledger["config"]
    ec2 = ec2 or boto3.client("ec2", region_name=cfg["region"])
    ids = [r["instance_id"] for r in ledger["runs"] if r["run"] == run and r["status"] == "running"]
    if not ids:
        raise SystemExit(f"no running instance for {run!r}")
    ec2.terminate_instances(InstanceIds=ids)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("reconcile")
    k = sub.add_parser("kill")
    k.add_argument("--run", required=True)
    la = sub.add_parser("launch")
    la.add_argument("--run", required=True)
    la.add_argument("--hours", type=float, required=True)
    la.add_argument("--script", type=Path, required=True, help="bash run on the instance")
    la.add_argument("--ami", required=True)
    la.add_argument("--key-name")
    la.add_argument("--subnet")
    la.add_argument("--sg")
    la.add_argument("--iam-profile", help="instance profile with S3 access to the data bucket")
    la.add_argument("--dry-run", action="store_true", help="budget check only")
    a = p.parse_args(argv)

    ledger = load_ledger()
    if a.cmd == "status":
        print(json.dumps(totals(ledger), indent=2))
        for r in ledger["runs"]:
            print(f"  {r['run']:<28} {r['status']:<8} worst ${r['worst_case_usd']:.2f}"
                  f"  cost {r['cost_usd']}")
    elif a.cmd == "reconcile":
        for r in reconcile(ledger):
            print(f"closed {r['run']}: ${r['cost_usd']:.2f}")
        print(json.dumps(totals(ledger), indent=2))
    elif a.cmd == "kill":
        kill(ledger, a.run)
        print(f"terminate requested for {a.run}; run `reconcile` after it stops")
    elif a.cmd == "launch":
        ok, cost, t = check_affordable(ledger, a.hours)
        print(f"worst case ${cost:.2f}; {t}")
        if a.dry_run:
            sys.exit(0 if ok else 1)
        e = launch(ledger, a.run, a.hours, a.script.read_text(), a.ami, a.key_name, a.subnet,
                   a.sg, a.iam_profile)
        print(json.dumps(e, indent=2))


if __name__ == "__main__":
    main()
