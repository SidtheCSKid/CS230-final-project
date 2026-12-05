"""Budget guard tests against a mocked EC2 (moto). No real AWS calls."""

import base64
import importlib.util
from pathlib import Path

import boto3
import pytest
from moto import mock_aws

spec = importlib.util.spec_from_file_location(
    "budget", Path(__file__).resolve().parents[1] / "scripts" / "aws" / "budget.py"
)
budget = importlib.util.module_from_spec(spec)
spec.loader.exec_module(budget)


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(budget, "LEDGER", tmp_path / "ledger.json")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    return budget.load_ledger(tmp_path / "ledger.json")


def _save(led):  # save_ledger default arg was bound at import; pass path explicitly
    budget.save_ledger(led, budget.LEDGER)


def test_worst_case_includes_ebs(ledger):
    cfg = ledger["config"]
    assert budget.worst_case(cfg, 10) == pytest.approx(10 * (0.60 + 100 * 0.08 / 720))


def test_refuses_over_budget(ledger):
    ok, cost, _ = budget.check_affordable(ledger, 30)  # 30 h x ~0.61 > 15
    assert not ok and cost > 15
    ok, _, _ = budget.check_affordable(ledger, 20)
    assert ok


def test_reserved_counts_against_budget(ledger):
    ledger["runs"].append({"run": "a", "status": "running", "worst_case_usd": 10.0})
    ledger["runs"].append({"run": "b", "status": "done", "worst_case_usd": 3, "cost_usd": 2.0})
    t = budget.totals(ledger)
    assert t["left"] == pytest.approx(3.0)
    assert not budget.check_affordable(ledger, 5)[0]


def test_user_data_kills_first(ledger):
    ud = budget.user_data("echo hi", 1.5)
    lines = ud.splitlines()
    assert lines[1] == "shutdown -h +90"
    assert "echo hi" in ud


@mock_aws
def test_launch_and_reconcile(ledger, monkeypatch):
    monkeypatch.setattr(budget, "save_ledger", lambda led, path=None: None)
    ec2 = boto3.client("ec2", region_name="us-east-2")
    ami = ec2.describe_images(Owners=["amazon"])["Images"][0]["ImageId"]
    e = budget.launch(ledger, "r1", 2.0, "echo train", ami, None, None, None, None, ec2=ec2)
    assert e["status"] == "running"
    inst = ec2.describe_instances(InstanceIds=[e["instance_id"]])["Reservations"][0]["Instances"][0]
    attr = ec2.describe_instance_attribute(
        InstanceId=e["instance_id"], Attribute="instanceInitiatedShutdownBehavior")
    assert attr["InstanceInitiatedShutdownBehavior"]["Value"] == "terminate"
    tags = {t["Key"]: t["Value"] for t in inst["Tags"]}
    assert tags["ume-run"] == "r1"
    ud = ec2.describe_instance_attribute(InstanceId=e["instance_id"], Attribute="userData")
    assert b"shutdown -h +120" in base64.b64decode(ud["UserData"]["Value"])
    # duplicate name refused
    with pytest.raises(SystemExit):
        budget.launch(ledger, "r1", 1.0, "x", ami, None, None, None, None, ec2=ec2)
    # still running -> reconcile leaves it
    assert budget.reconcile(ledger, ec2=ec2) == []
    ec2.terminate_instances(InstanceIds=[e["instance_id"]])
    closed = budget.reconcile(ledger, ec2=ec2)
    assert len(closed) == 1 and closed[0]["status"] == "done"
    assert 0 <= closed[0]["cost_usd"] <= e["worst_case_usd"]
