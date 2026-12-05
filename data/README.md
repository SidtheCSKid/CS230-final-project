# data/

Everything in this folder except this README is gitignored. Download datasets here locally or on the AWS instance.

Layout. Configs give paths relative to the repo root (e.g. `data/raw/rwc`).

```
data/
  raw/          downloads exactly as received, never modified
    moisesdb/         MoisesDB v0.1 (139 GB)
    rwc/RWC-{C,G,J,P,R}/   RWC 2.0 WAVs
    medleydb_sample/  MedleyDB sample
    real/iphone/      your own phone recordings (IMG_*.MOV; not distributed)
    real/web/         web-sourced live recordings for the listening test (not distributed)
  meta/real/catalog.csv  per-recording metadata + audio stats (scripts/catalog_real.py)
  labels/real_recordings.yaml  hand labels for the real recordings (content, session, split; not distributed)
  meta/rwc/metadata.csv  RWC metadata (semicolon-separated, with a GenreMain column), read by build_rwc_jazz.py
  pretrained/mert_v1_95m/  MERT-v1-95M weights (m-a-p/MERT-v1-95M on Hugging Face)
  cache/real_catalog/sheets/  contact sheets: video frames + spectrogram per recording
  assets/       degradation assets (e.g. poliphone/ phone IRs)
  clean/        built clean sets (training targets), e.g. clean_moisesdb_v2/ (full mixes, current) and clean_moisesdb_v1/ (instrumental, superseded)
  irs/mic/      microphone impulse responses
  irs/room/     room impulse responses
  noise/        noise clips
  pairs/        generated pairs, e.g. pairs_moisesdb2_deg1/: <split>/<song_id>/<chunk>_<k>.flac (degraded only),
                index.csv (clean file + offset + shared gain per pair), params.jsonl, dataset.json
  real_eval/    10 s clips cut from the real recordings, e.g. real_iphone_v1/
```

Naming. A built set's name says kind, source and version, and is the same in its folder, config and dataset.json:
- `clean_<source>_v<N>`: clean targets, e.g. `clean_moisesdb_v2`, `clean_rwcjazz_v1`.
- `pairs_<source><N>_deg<M>`: clean set N through degradation recipe `deg_v<M>`, e.g. `pairs_moisesdb2_deg1`. Add a suffix only if pair settings change (e.g. `_c5s` for 5 s chunks).
- `real_<device>_v<N>`: real recordings, e.g. `real_iphone_v1`.
- Splits are folders or a `split` column, never part of a name: `train`, `train_dev` (held out, same distribution as train), `dev` (real data), `test`, plus `kad_ref` for the KAD studio reference.

Sources, licenses and download locations are listed in the top-level `README.md`. None of the data is redistributed here.
