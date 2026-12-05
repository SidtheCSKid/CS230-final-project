import json

import numpy as np
import soundfile as sf

from ume.data.moisesdb import load_stems, mix_of


def _song(tmp_path):
    """Fake song where 'drums' is listed in two separate stem entries (as in real MoisesDB)."""
    d = tmp_path / "song1"
    sr = 44100
    def entry(stem, ttype, tid):
        return {"stemName": stem, "tracks": [{"trackType": ttype, "id": tid, "extension": "wav"}]}

    stems = [entry("drums", "kick_drum", "a"), entry("drums", "snare_drum", "b"),
             entry("vocals", "lead", "c")]
    vals = {"a": 0.1, "b": 0.2, "c": 0.4}
    for s in stems:
        for t in s["tracks"]:
            f = d / s["stemName"] / f"{t['id']}.wav"
            f.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(f), np.full((sr, 2), vals[t["id"]], dtype=np.float32), sr, subtype="FLOAT")
    meta = {"song": "x", "artist": "y", "genre": "rock", "stems": stems}
    (d / "data.json").write_text(json.dumps(meta))
    return d


def test_repeated_stem_entries_are_summed(tmp_path):
    _, stems, tracks, sr = load_stems(_song(tmp_path))
    assert sr == 44100
    assert np.allclose(stems["drums"], 0.3)
    assert tracks["drums"] == ["kick_drum", "snare_drum"]
    assert np.allclose(mix_of(stems), 0.7)


def test_exclude_vocals(tmp_path):
    _, stems, _, _ = load_stems(_song(tmp_path), exclude=("vocals",))
    assert set(stems) == {"drums"}
    assert np.allclose(mix_of(stems), 0.3)
