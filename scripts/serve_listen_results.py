"""Local monitor for listening-test answers.

Reads Supabase and serves listening_app/results/index.html.

The `responses` table is insert-only for the public key (no public read), so this reads with the
project's secret key from SUPABASE_SECRET_KEY (environment or the repo's gitignored .env). The key
stays in this process: the page only ever sees /api/data. Binds to 127.0.0.1.

  GET /          the dashboard page
  GET /api/data  {rows: [...], systems, stimuli, demo, fetched}

Usage:
  uv run python scripts/serve_listen_results.py [--config configs/listening_test_v1.yaml] [--demo]
--demo serves made-up answers (marked DEMO on the page) to check the page before real data.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import random
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
PAGE = REPO / "listening_app/results/index.html"


KEY_NAMES = ("SUPABASE_SECRET_KEY", "SUPABASE_KEY")


def secret_key() -> str | None:
    for name in KEY_NAMES:
        if os.environ.get(name):
            return os.environ[name].strip()
    env = REPO / ".env"
    if env.exists():
        for ln in env.read_text().splitlines():
            k, _, v = ln.partition("=")
            if k.strip().removeprefix("export ").strip() in KEY_NAMES:
                return v.strip().strip("'\"")
    return None


def fetch_rows(cfg: dict, key: str) -> list[dict]:
    url = f"{cfg['supabase_url']}/rest/v1/{cfg['table']}?select=*&order=created_at.asc"
    headers = {"apikey": key}
    if key.startswith("eyJ"):  # legacy service_role JWT also needs the bearer header
        headers["Authorization"] = f"Bearer {key}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=15) as r:
        return json.loads(r.read())


def demo_rows(manifest: dict, n: int = 14) -> list[dict]:
    """Made-up answers with a per-system bias, only for checking the page."""
    rng = random.Random(0)
    systems = manifest["systems"]
    bias = {s: rng.uniform(-1.2, 1.2) for s in systems}
    stims = [s for s in manifest["stimuli"] if s.get("role") != "practice"]
    t0 = datetime.datetime(2026, 12, 5, 18, 0, tzinfo=datetime.UTC)
    rows = []
    for i in range(n):
        start = t0 + datetime.timedelta(minutes=37 * i)
        trials = []
        for j, st in enumerate(rng.sample(stims, len(stims))):
            order = rng.sample(systems, len(systems))
            rating = {s: max(1, min(5, round(3 + bias[s] + rng.gauss(0, 0.9)))) for s in order}
            ms = {s: int(max(0, rng.gauss(7000, 3500))) for s in order}
            trials.append(
                {
                    "n": j,
                    "stim": st["id"],
                    "source": st["source"],
                    "order": order,
                    "rating": rating,
                    "listen_ms": ms,
                    "plays": {s: rng.randint(1, 3) for s in order},
                }
            )
        dur = rng.uniform(6, 16)
        rows.append(
            {
                "id": i + 1,
                "pid": f"demo{i:02d}",
                "created_at": (start + datetime.timedelta(minutes=dur)).isoformat(),
                "payload": {
                    "started": start.isoformat(),
                    "finished": (start + datetime.timedelta(minutes=dur)).isoformat(),
                    "device": rng.choice(["iPhone", "Mac", "Android", "Windows"]),
                    "comment": rng.choice(["", "", "fun!", "B and E sounded similar", ""]),
                    "audio_errors": [] if rng.random() > 0.15 else ["18:02:11 ctx suspended"],
                    "trials": trials,
                },
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/listening_test_v1.yaml")
    ap.add_argument("--port", type=int)
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load((REPO / a.config).read_text())["results"]
    manifest = json.loads((REPO / cfg["manifest"]).read_text())
    stim_info = {
        s["id"]: {"source": s["source"], "role": s.get("role", "test")} for s in manifest["stimuli"]
    }
    key = secret_key()
    if not a.demo and not key:
        print(
            "No SUPABASE_SECRET_KEY (env or .env); the page shows how to add it. --demo: fake data."
        )

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):  # quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if path != "/api/data":
                return self._send(404, b"not found", "text/plain")
            out = {
                "systems": manifest["systems"],
                "stimuli": stim_info,
                "demo": a.demo,
                "exclude_pid_prefix": cfg.get("exclude_pid_prefix", []),
                "exclude_pids": cfg.get("exclude_pids") or [],
                "fetched": datetime.datetime.now(datetime.UTC).isoformat(),
            }
            try:
                if a.demo:
                    out["rows"] = demo_rows(manifest)
                elif not key:
                    out["error"] = "no_key"
                else:
                    out["rows"] = fetch_rows(cfg, key)
            except Exception as e:  # network / auth: show it on the page, keep serving
                out["error"] = f"{type(e).__name__}: {e}"
            self._send(HTTPStatus.OK, json.dumps(out).encode(), "application/json")

    port = a.port or cfg.get("port", 8781)
    print(f"listening results → http://localhost:{port}{'  (DEMO data)' if a.demo else ''}")
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


if __name__ == "__main__":
    main()
