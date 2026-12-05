"""Render SonicMaster (Melechovsky et al., ICML 2026) on whole recordings, automatic mode.

Runs on the GPU instance (scripts/aws/sonicmaster_job.sh), not on the Mac (the official code is
CUDA-or-CPU). Mirrors the official infer_single.py (AMAAI-Lab/SonicMaster @ ab32b2d): stereo at
44.1 kHz, 30 s chunks with 10 s overlap, the previous chunk's last 10 s re-encoded as audio
conditioning, linear crossfade. Differences, all from the official repo's own batch script
(inference_ptload_batch.py: text = [""] → automatic mode, num_inference_steps=100):
  - prompt "" (automatic restoration, no text instruction)
  - --steps default 100 (infer_single.py defaults to 10)
  - the Stable Audio Open VAE is loaded from a local folder (staged on S3), so no HF token is
    needed on the instance; one process renders every file.

    python scripts/sonicmaster_render.py --repo SonicMaster --ckpt sm/model.safetensors \
        --vae-dir sao --out out/ in1.wav in2.wav
Output: <out>/<stem>_sonicmaster.wav (44.1 kHz stereo, as the model emits).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
import yaml

FS = 44100  # SonicMaster's rate (infer_single.py --fs default)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="clone of AMAAI-Lab/SonicMaster")
    ap.add_argument("--ckpt", required=True, help="model.safetensors")
    ap.add_argument("--vae-dir", required=True, help="stable-audio-open-1.0 snapshot (has vae/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--prompt", default="")
    ap.add_argument("--chunk-s", type=int, default=30)
    ap.add_argument("--overlap-s", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("inputs", nargs="+")
    a = ap.parse_args()
    sys.path.insert(0, a.repo)
    from diffusers import AutoencoderOobleck
    from model import TangoFlux
    from safetensors.torch import load_file

    dev = "cuda"
    cfg = yaml.safe_load((Path(a.repo) / "configs/tangoflux_config.yaml").read_text())
    model = TangoFlux(config=cfg["model"])
    print(model.load_state_dict(load_file(a.ckpt), strict=False))
    model.to(dev).eval()
    vae = AutoencoderOobleck.from_pretrained(a.vae_dir, subfolder="vae").to(dev).eval()

    chunk, overlap = a.chunk_s * FS, a.overlap_s * FS
    stride = chunk - overlap
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for path in a.inputs:
        t0 = time.time()
        audio, sr = torchaudio.load(path)
        audio = audio.repeat(2, 1) if audio.shape[0] == 1 else audio[:2]
        audio = torchaudio.functional.resample(audio, sr, FS) if sr != FS else audio
        n = audio.shape[1]
        chunks = []
        for s in range(0, n, stride):
            c = audio[:, s : s + chunk]
            chunks.append(torch.nn.functional.pad(c, (0, chunk - c.shape[1])))
            if s + chunk >= n:
                break
        with torch.no_grad():
            lat = torch.cat([vae.encode(torch.stack(chunks[i : i + 4]).to(dev)).latent_dist.mode()
                             for i in range(0, len(chunks), 4)])  # fmt: skip
            dec, prev = [], None
            for i in range(lat.shape[0]):
                z = model.inference_flow(lat[i : i + 1].transpose(1, 2), a.prompt,
                                         audiocond_latents=prev, num_inference_steps=a.steps,
                                         timesteps=None, guidance_scale=1.0, duration=a.chunk_s,
                                         seed=a.seed, disable_progress=True,
                                         num_samples_per_prompt=1, callback_on_step_end=None,
                                         solver="Euler")  # fmt: skip
                w = torch.clamp(vae.decode(z.transpose(2, 1)).sample.cpu(), -1, 1)
                dec.append(w)
                prev = vae.encode(w[:, :, -overlap:].to(dev)).latent_dist.mode().transpose(1, 2)
        # Stitch by absolute position. The official code (infer_single.py L173-181) assumes each
        # decoded chunk is exactly chunk_s long, but the VAE returns whole latent frames (2048
        # samples), so a 30 s chunk decodes to 29.954 s and every later chunk lands 46.4 ms early,
        # with the crossfade blending two copies 46 ms apart (measured on sonicmaster_v1, 12-04).
        # Here chunk i starts at
        # i*stride and the crossfade covers only the samples that actually overlap.
        final = dec[0]
        for i, w in enumerate(dec[1:], 1):
            s = i * stride
            ov = final.shape[-1] - s
            assert 0 < ov <= w.shape[-1], (i, ov)
            al = torch.linspace(1.0, 0.0, ov).view(1, 1, -1)
            final = torch.cat([final[:, :, :s], final[:, :, s:] * al + w[:, :, :ov] * (1 - al),
                               w[:, :, ov:]], dim=2)  # fmt: skip
        print(f"  decoded chunk lengths {sorted({w.shape[-1] for w in dec})} (chunk {chunk})",
              flush=True)
        final = torch.nn.functional.pad(final, (0, max(0, n - final.shape[-1])))[:, :, :n]
        f = out / f"{Path(path).stem.replace('_mono48k', '')}_sonicmaster.wav"
        sf.write(f, final.squeeze(0).numpy().T, FS)
        print(f"{f.name}: {n / FS:.1f} s audio, {len(chunks)} chunks, {time.time() - t0:.0f} s",
              flush=True)


if __name__ == "__main__":
    main()
