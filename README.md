# Universal Music Enhancement

Code for a Stanford CS230 (Autumn 2026) final project. The task is to take a phone recording of live music and restore it to studio-like quality in one pass, removing noise, room reverb, mic and device coloration, codec artifacts and bandwidth loss. The approach adapts FINALLY (Babaev et al., NeurIPS 2024, arXiv 2410.05920) from speech to music. A HiFi++-style generator is trained at 16 kHz on clean studio music with synthetic degradations (stage 1), fine-tuned with an LS-GAN and multi-scale STFT discriminators (stage 2), and extended to 48 kHz with an upsampling head (stage 3).

Results and their discussion are in the final report. This README only describes how to run the code.

## Layout

```
src/ume/        library code
  data/         degradation pipeline, pair reading, training dataset, room reverb
  models/       HiFi++ generator (hifipp.py), MS-STFT discriminator (msstftd.py), stage-3 generator (stage3.py)
  losses/       MR-STFT losses, LS-GAN and feature matching, MERT conv-feature loss
  eval/         metrics (LSD, HF-LSD, SI-SDR, bandwidth), non-learned baselines
  opt/          LR schedule, EMA, augmentation
scripts/        data builds, training, evaluation, listening-test rendering, figures
scripts/aws/    spot-instance launch and budget guard
configs/        every dataset, degradation, training and evaluation setting
tests/          pytest suite (runs without any data)
docs/finally_reference.md   notes on FINALLY and HiFi++ used while implementing
reports/figures/            figures in the report
listening_app/results/      local results page served by scripts/serve_listen_results.py
```

## Install

Needs [uv](https://docs.astral.sh/uv/), Python 3.12 and ffmpeg on the PATH.

```bash
uv sync
uv run python scripts/env_check.py   # torch, MPS/CUDA, audio I/O, ffmpeg
uv run pytest -q
```

Copy `.env.example` to `.env` only if you use the listening-test monitor. The AWS scripts read their settings from environment variables (see Train).

## Data

No audio, datasets, labels or model weights are in this repository. Download each source yourself under its own license and put it at the path shown. `data/README.md` describes the folder layout.

| Source | Used for | License | Where to get it | Path |
|---|---|---|---|---|
| MoisesDB v0.1 | training targets (full mixes) | CC BY-NC-SA 4.0 | https://github.com/moises-ai/moises-db | `data/raw/moisesdb/moisesdb_v0.1` |
| RWC Music Database (jazz pieces) | jazz synthetic test set | CC BY-NC 4.0 | https://zenodo.org/records/18656623 | `data/raw/rwc`, metadata at `data/meta/rwc/metadata.csv` |
| POLIPHONE phone mic IRs | phone mic responses in the degradation | CC BY 4.0 | https://zenodo.org/records/13903412 | `data/assets/poliphone/IRs_devices` |
| MERT-v1-95M | generator conditioning, optional feature loss | CC BY-NC 4.0 | https://huggingface.co/m-a-p/MERT-v1-95M | `data/pretrained/mert_v1_95m` |
| Phone recordings of live music | real dev and test clips | not distributed | your own recordings | `data/raw/real/iphone`, labels in `data/labels/real_recordings.yaml` |

`src/ume/data/panns_sed.py` (a PANNs port) needs the `Cnn14_DecisionLevelMax_mAP=0.385.pth` checkpoint from https://zenodo.org/records/3987831 (CC BY 4.0). It was only used to prepare stage-3 data, which this repository does not include (see Not included).

## Build the datasets

```bash
# Clean training targets (MoisesDB full mixes, mono)
uv run python scripts/build_moisesdb_clean.py --config configs/clean_moisesdb_v2.yaml

# Synthetic (degraded, clean) training pairs, resumable
uv run python scripts/build_pairs.py --config configs/pairs_moisesdb2_deg1.yaml

# Jazz synthetic test set (44.1 kHz and 48 kHz builds)
uv run python scripts/build_rwc_jazz.py --config configs/clean_rwcjazz_v1.yaml
uv run python scripts/build_rwc_jazz.py --config configs/clean_rwcjazz_v2.yaml
uv run python scripts/build_pairs.py --config configs/pairs_rwcjazz1_deg1.yaml
uv run python scripts/build_pairs.py --config configs/pairs_rwcjazz2_deg1.yaml

# Real clips (reference-free), cut into 10 s chunks per split
uv run python scripts/build_real_eval.py --config configs/real_iphone_v1.yaml
uv run python scripts/build_real_eval.py --config configs/real_iphone_v2.yaml
uv run python scripts/build_real_eval.py --config configs/real_iphone_v3.yaml
```

The degradation ranges and probabilities are in `configs/deg_v1.yaml` and are implemented in `src/ume/data/degrade.py`. Which source goes to which split is in `configs/splits.yaml`. The evaluation sets are listed in `configs/testsets.yaml`.

## Train

`scripts/train.py` trains every stage. A config with a `gan:` block trains stage 2, and a config with a `stage3:` block hands off to `scripts/train_s3.py`. Each run writes `runs/train/<run>/` (config, loss and eval CSVs, audio snapshots, checkpoints). `--resume <run>` continues from `ckpt/last.pt`.

The final model is a chain of three runs. Each `init_from` in the configs points at a local checkpoint under `runs/train/` and also accepts an `s3://` URI.

```bash
# Stage 1: 16 kHz, MR-STFT loss, MERT conditioning. The final model uses step 40k (EMA).
uv run python scripts/train.py --config configs/train_v3_s1_100k.yaml --name s1_100k_v1 --steps 40000

# Stage 2: LS-GAN fine-tune from s1_100k_v1 step 40k. The final model uses step 5k (EMA).
uv run python scripts/train.py --config configs/train_v3_r8_g3.yaml --name r8_g3_v1

# Stage 3: 48 kHz upsampling head on r8_g3_v1 step 5k. The final model uses step 25k (EMA).
uv run python scripts/train.py --config configs/train_v4_s3_jazz.yaml --name s3_jazz_v1 --steps 25000
```

`configs/train_v4_bw1_24k.yaml` is a stage-1 run at 24 kHz. `configs/train_v1.yaml` is the first-model config, also used by the tests. `scripts/s3_go_rule.py` computes the stage-3 continue/stop rule from a run's eval CSVs. `scripts/serve_runs.py` serves a live training monitor (`scripts/run_monitor.html`). `scripts/diagnose_ckpts.py` and `scripts/rescore_ckpts.py` re-score saved stage-1 checkpoints.

Training on AWS spot instances:

```bash
export UME_BUCKET=s3://your-bucket UME_KEY_NAME=your-key-pair \
       UME_SECURITY_GROUP=your-security-group UME_INSTANCE_PROFILE=your-instance-profile
uv run python scripts/aws/guarded_launch.py launch --run s1_100k_v1 \
    --config configs/train_v3_s1_100k.yaml --hours 6 --steps 40000
bash scripts/aws/pull_run.sh s1_100k_v1          # mirror the run folder into runs/train/
```

`launch_train.sh` uploads the code to the bucket and starts the instance. On the instance, `train_spot.sh` syncs the data listed in the config, trains, and syncs the run folder back. `guarded_launch.py` checks a cost budget before each launch and records it in a ledger (`runs/aws_ledger.json`, or `$UME_LEDGER`). Python scripts that pull checkpoints read the bucket from `UME_BUCKET` or from `configs/aws.yaml`. The scripts assume region us-east-2 and a us-east-2 AMI.

## Evaluate

```bash
# Non-learned baselines on every test set (build the DSP target spectrum once first)
uv run python scripts/run_baseline.py --build-ltas
uv run python scripts/run_baseline.py --system identity
uv run python scripts/run_baseline.py --system dsp
uv run python scripts/evaluate.py

# Final evaluation of input, DSP, stage 1, stage 2 and stage 3 on the frozen test sets
uv run python scripts/final_eval.py --config configs/final_eval_s29.yaml
uv run python scripts/final_eval.py --config configs/final_eval_s3_25k.yaml --s3-only
```

`final_eval.py` writes `per_clip.csv` and `summary.csv` per test set under the config's `out_dir`. The metrics are loudness-matched log-spectral distance (LSD) at 16 kHz and 48 kHz, and LSD above 8 kHz. Settings are in the config.

`scripts/enhance.py` runs a stage-1 or stage-2 checkpoint on a folder of audio files. `scripts/render_listening_test.py` is the entry point for the full stage-3 model. It renders every system on the clips listed in `configs/listening_test_v1.yaml` and needs the three checkpoints above on disk.

## Listening test

```bash
uv run python scripts/cut_external_master.py --system bandlab --testsets real_test_v3 real_web_test
uv run python scripts/render_listening_test.py --config configs/listening_test_v1.yaml
uv run python scripts/serve_listen_results.py
```

`cut_external_master.py` cuts a whole recording processed by an outside service into the test clips. `scripts/sonicmaster_render.py` (run on a GPU instance by `scripts/aws/sonicmaster_job.sh`) renders the SonicMaster baseline. `serve_listen_results.py` reads ratings from a Supabase table. Set `supabase_url` in `configs/listening_test_v1.yaml` and `SUPABASE_SECRET_KEY` in `.env` to use it. It also reads the stimulus manifest that `render_listening_test.py` writes (`results.manifest`).

## Figures

```bash
uv run python scripts/fig_dataset.py           # degradation chain and an example pair
uv run python scripts/fig_results.py --offline # listening-test and LSD figures
```

Both write to `reports/figures/`. `fig_results.py` needs the final-eval `summary.csv` files under `runs/` and the cached listening ratings (`--offline`), or Supabase access.

## Report sections and code

| Report section | Code and configs |
|---|---|
| 3 Dataset | `build_moisesdb_clean.py`, `build_pairs.py`, `build_rwc_jazz.py`, `build_real_eval.py`, `src/ume/data/`, `configs/clean_*.yaml`, `configs/deg_v1.yaml`, `configs/pairs_*.yaml`, `configs/real_*.yaml`, `configs/splits.yaml` |
| 4 Methods | `src/ume/models/`, `src/ume/losses/`, `train.py`, `train_s3.py`, `configs/train_v3_s1_100k.yaml`, `configs/train_v3_r8_g3.yaml`, `configs/train_v4_s3_jazz.yaml` |
| 5 Experiments | `final_eval.py`, `run_baseline.py`, `evaluate.py`, `render_listening_test.py`, `fig_results.py`, `configs/final_eval_*.yaml`, `configs/listening_test_v1.yaml`, `configs/testsets.yaml` |

## Not included

- Audio, datasets, hand labels, checkpoints and run folders. The datasets are under non-commercial or share-alike licenses, the phone recordings are personal, and the web clips used in the listening test belong to their owners.
- Trained weights.
- The stage-3 training data (`pairs_jazzyt1_deg1`, built from live studio jazz videos) and the scripts that fetched and segmented it. `configs/train_v4_s3_jazz.yaml` still names that data, so stage 3 cannot be retrained from this repository as is.
- Listening-test ratings and the listening-test web app.
- Exploratory diagnostics and data-curation tools that the report does not use.

## Third-party code

Full license texts for adapted code are in `THIRD_PARTY_NOTICES.md`.

- `src/ume/models/msstftd.py` is ported from EnCodec (facebookresearch/encodec, MIT License, Copyright (c) Meta Platforms, Inc. and affiliates), credited in the file header.
- `src/ume/data/panns_sed.py` is ported from PANNs (qiuqiangkong/audioset_tagging_cnn, MIT License), credited in the file header.
- `src/ume/models/hifipp.py` was written from the HiFi++ paper and the layer shapes of a public mirror. No code was copied.
- MERT-v1-95M (CC BY-NC 4.0), MoisesDB (CC BY-NC-SA 4.0) and RWC (CC BY-NC 4.0) are used under their licenses and are not redistributed.
