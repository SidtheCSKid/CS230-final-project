import importlib.util
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

from ume.data.pairs import load_pair

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_pairs", REPO / "scripts/build_pairs.py")
bp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bp)


def test_render_song_roundtrip(tmp_path, monkeypatch):
    sr = 44100
    rng = np.random.default_rng(0)
    clean = (0.1 * rng.standard_normal(int(25 * sr))).astype(np.float32)  # 2 full 10 s chunks
    clean[int(20 * sr) :] = 0  # partial tail is dropped anyway
    f = tmp_path / "song.flac"
    sf.write(f, clean, sr, subtype="PCM_24")
    monkeypatch.setattr(bp, "REPO", tmp_path)

    cfg = yaml.safe_load((REPO / "configs/pairs_moisesdb2_deg1.yaml").read_text())
    cfg.update(variants={"train": 2, "train_dev": 1, "test": 1})
    deg = yaml.safe_load((REPO / "configs/deg_v1.yaml").read_text())
    deg["mic"]["phone_ir"]["dir"] = str(REPO / deg["mic"]["phone_ir"]["dir"])
    deg["room"]["p"] = 0.0  # keep the test fast
    row = {"split": "train", "song_id": "abcd1234", "artist": "a", "genre": "g",
           "clean_path": "song.flac"}  # fmt: skip
    monkeypatch.chdir(tmp_path)
    recs = bp.render_song(row, cfg, deg, tmp_path / "out")
    assert len(recs) == 4  # 2 chunks x 2 variants
    assert {r["start"] for r in recs} == {0, 10 * sr}
    again = bp.render_song(row, cfg, deg, tmp_path / "out2")  # same seeds -> same params
    assert [r["params"] for r in recs] == [r["params"] for r in again]
    for r in recs:
        y, x = load_pair(r, tmp_path / "out", sr)
        assert len(y) == len(x) == 10 * sr
        assert max(np.abs(y).max(), np.abs(x).max()) <= cfg["peak_ceiling"] + 1e-3
        np.testing.assert_allclose(x, clean[r["start"] : r["start"] + r["n"]] * r["gain"],
                                   atol=1e-5)  # fmt: skip
