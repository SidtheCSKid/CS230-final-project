"""Cut an externally processed full recording (e.g. BandLab Mastering) into the real test clips.

Some systems (online mastering services) can only process whole recordings by hand. Upload
`runs/listen/<system>/upload/<stem>_mono48k.wav` (the full recording, mono 48 kHz) and save the
result as `runs/listen/<system>/download/<stem>_<system>.wav`. This script downmixes it to mono,
resamples to 48 kHz (Kaiser sinc, as build_real_eval.py), removes the service's constant delay
(found by cross-correlation against the upload), then cuts the same 10 s windows as each real set's
index.csv and applies the same per-clip gain as the input clip. Output matches run_baseline.py:
runs/baselines/<system>/<testset>/<file>.flac + index.csv.

    uv run python scripts/cut_external_master.py --system bandlab \
        --testsets real_test_v3 real_web_test
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

REPO = Path(__file__).resolve().parents[1]
SR = 48000
MAX_LAG = 4800  # ±100 ms search window


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    import torch
    import torchaudio.functional as AF

    if sr_in == sr_out:
        return x
    return AF.resample(torch.from_numpy(x).float(), sr_in, sr_out, lowpass_filter_width=64,
                       rolloff=0.9475937167399596, resampling_method="sinc_interp_kaiser",
                       beta=14.769656459379492).numpy()  # fmt: skip


def find_lag(ref: np.ndarray, y: np.ndarray) -> tuple[int, float]:
    """Lag (samples) such that y[t + lag] ≈ ref[t], from a 20 s window starting at 5 s."""
    start = min(5 * SR, max(0, len(ref) - 25 * SR))
    a = ref[start : start + 20 * SR]
    b = y[max(0, start - MAX_LAG) : start + len(a) + MAX_LAG]
    off = start - max(0, start - MAX_LAG)
    n = len(a) + len(b)
    c = np.fft.irfft(np.fft.rfft(b, n) * np.conj(np.fft.rfft(a, n)), n)[: len(b) - len(a) + 1]
    lag = int(np.argmax(c)) - off
    seg = y[start + lag : start + lag + len(a)]
    return lag, float(np.corrcoef(a, seg)[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--testsets", nargs="+", required=True)
    args = ap.parse_args()
    sets = yaml.safe_load((REPO / "configs/testsets.yaml").read_text())["testsets"]
    src = REPO / "runs/listen" / args.system

    cache: dict[str, tuple[np.ndarray, int, float]] = {}
    for ts in args.testsets:
        spec = sets[ts]
        assert spec["kind"] == "real", ts
        out = REPO / "runs/baselines" / args.system / ts
        rows = []
        with open(REPO / spec["dir"] / "index.csv") as fh:
            clips = [r for r in csv.DictReader(fh) if r["split"] == spec["split"]]
        for r in clips:
            stem = Path(r["source"]).stem
            if stem not in cache:
                y, sr_y = sf.read(src / "download" / f"{stem}_{args.system}.wav", always_2d=True)
                y = resample(y.mean(1), sr_y, SR)
                ref, sr_r = sf.read(src / "upload" / f"{stem}_mono48k.wav")
                assert sr_r == SR
                lag, corr = find_lag(ref, y)
                cache[stem] = (y, lag, corr)
                print(f"{stem}: lag {lag} samples, corr {corr:.3f}")
            y, lag, _ = cache[stem]
            n = int(round(10.0 * SR))
            s = int(round(float(r["start_s"]) * SR)) + lag
            # a lag can push the window a few samples past either end of the file
            # (e.g. lag −1 on the first chunk); pad with zeros there, but never by more than 10 ms
            lo, hi = max(0, -s), max(0, s + n - len(y))
            assert lo + hi <= SR // 100, (stem, r["chunk"], lo, hi)
            clip = np.pad(y[max(0, s) : s + n], (lo, hi))
            assert len(clip) == n, (stem, r["chunk"])
            clip = clip * float(r["gain"])
            peak = float(np.abs(clip).max())
            if peak > 0.99:
                clip = clip * 0.99 / peak
            dst = out / r["file"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            sf.write(dst, clip, SR, format="FLAC", subtype="PCM_16")
            rows.append({"file": r["file"], "out": str(dst.relative_to(REPO))})
        with open(out / "index.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["file", "out"])
            w.writeheader()
            w.writerows(rows)
        info = {"system": args.system, "testset": ts, "clips": len(rows),
                "lags": {k: v[1] for k, v in cache.items()},
                "corr": {k: round(v[2], 4) for k, v in cache.items()}}  # fmt: skip
        (out / "run.json").write_text(json.dumps(info, indent=1))
        print(ts, len(rows), "clips →", out.relative_to(REPO))


if __name__ == "__main__":
    main()
