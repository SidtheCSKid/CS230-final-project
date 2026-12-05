"""Live monitor for training runs written by scripts/overfit.py.

Serves scripts/run_monitor.html plus:
  GET /api/runs          run folders under run_root, newest first
  GET /api/run/<name>    loss.csv, metrics.csv, eval steps (audio, spectrograms), config, done
  GET /files/<name>/...  any file inside a run folder (WAVs, spectrogram PNGs)

Read-only: nothing in the run folders is modified. The page polls every few seconds.

Usage:
  uv run python scripts/serve_runs.py [--config configs/overfit_v1.yaml] [--port 8769]
"""

from __future__ import annotations

import argparse
import csv
import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import yaml

REPO = Path(__file__).resolve().parents[1]
PAGE = Path(__file__).with_name("run_monitor.html")


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def run_info(run: Path) -> dict:
    cfg = (
        yaml.safe_load((run / "config.yaml").read_text()) if (run / "config.yaml").exists() else {}
    )
    # spec/<step>_p<i>.png per pair; older runs have spec/<step>.png for pair 0 only
    specs: dict[int, dict[int, str]] = {}
    pngs = sorted((run / "spec").glob("*.png")) if (run / "spec").exists() else []
    for p in pngs:
        step, _, pair = p.stem.partition("_p")
        specs.setdefault(int(step), {})[int(pair or 0)] = f"spec/{p.name}"
    evals = []
    for step, by_pair in sorted(specs.items()):
        audio = sorted(p.name for p in (run / "audio" / f"{step:06d}").glob("*.wav"))
        evals.append(
            {
                "step": step,
                "spec": by_pair,
                "audio": [f"audio/{step:06d}/{a}" for a in audio],
            }
        )
    return {
        "name": run.name,
        "config": cfg,
        "loss": read_csv(run / "loss.csv"),
        "metrics": read_csv(run / "metrics.csv"),
        "pairs": [
            {k: r[k] for k in ("song_id", "artist", "genre", "chunk", "k")}
            for r in read_csv(run / "pairs.csv")
        ],
        "evals": evals,
        "done": (run / "model.pt").exists(),
        # cost.json (optional): {"usd", "rate_usd_h", "updated", "final"}, written outside the
        # training script (e.g. by the AWS sync loop). Left out of mtime so it can't hide a stall.
        "cost": (
            json.loads((run / "cost.json").read_text()) if (run / "cost.json").exists() else None
        ),
        "mtime": max(
            (p.stat().st_mtime for p in run.rglob("*") if p.is_file() and p.name != "cost.json"),
            default=0,
        ),
    }


def make_handler(root: Path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep the terminal quiet; the page polls often
            pass

        def send(self, body: bytes, ctype: str, status=HTTPStatus.OK):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = unquote(self.path.split("?", 1)[0])
            if path in ("/", "/index.html"):
                return self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
            if path == "/api/runs":
                runs = [p for p in root.iterdir() if p.is_dir()] if root.exists() else []
                runs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
                return self.send(json.dumps([p.name for p in runs]).encode(), "application/json")
            if path.startswith("/api/run/"):
                run = (root / path.removeprefix("/api/run/")).resolve()
                if run.parent != root.resolve() or not run.is_dir():
                    return self.send(b"no such run", "text/plain", HTTPStatus.NOT_FOUND)
                return self.send(json.dumps(run_info(run)).encode(), "application/json")
            if path.startswith("/files/"):
                f = (root / path.removeprefix("/files/")).resolve()
                if root.resolve() not in f.parents or not f.is_file():
                    return self.send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
                ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
                return self.send(f.read_bytes(), ctype)
            return self.send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/overfit_v1.yaml", help="reads run_root from it")
    ap.add_argument("--port", type=int, default=8769)
    args = ap.parse_args()
    root = REPO / yaml.safe_load((REPO / args.config).read_text())["run_root"]
    print(f"monitoring {root} at http://localhost:{args.port}")
    ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(root)).serve_forever()


if __name__ == "__main__":
    main()
