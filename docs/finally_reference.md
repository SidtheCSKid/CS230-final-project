# FINALLY + DAPS reference

Verification status is marked per section. Re-check against the paper before relying on a detail that isn't here.

## FINALLY (VERIFIED from the paper)

Babaev et al., "FINALLY: fast and universal speech enhancement with studio-like quality," NeurIPS 2024, arXiv 2410.05920. Demo: https://samsunglabs.github.io/FINALLY-page/

### Data (Sec. 4.2, App. D)
- Clean speech:
  - LibriTTS-R at 16 kHz: large, medium quality. Used for content restoration in stages 1–2.
  - DAPS-clean at 48 kHz: about 5 hours, studio quality. Used for "aesthetic" polish in stage 3.
  - About 200 hours of clean data in total.
- **All training pairs are synthetic**, generated from clean audio. No real paired data was used for training.
- Whether pairs are generated on the fly or precomputed is **not stated** (checked Sec. 4.2, App. D.1–D.3, 2026-11-16), and the training code is not released (NeurIPS checklist Q5: "We do not open the code for training").
- Degradation pipeline (App. D.2), assembled by the authors from existing parts:
  1. Convolve with a random **microphone impulse response** (Microphone Impulse Response project, http://micirp.blogspot.com/).
  2. With probability 0.8, convolve with a **room impulse response** from the DNS dataset.
  3. Mix in **noise** from the DNS Challenge dataset.
  4. Apply **torchaudio effects** with random parameters:

| Effect | Prob. | Parameter range |
|---|---|---|
| acrusher (bits) | 0.25 | 1–9 |
| crystalizer (intensity) | 0.4 | 1–4 |
| flanger (depth) | 0.15 | 1–8 |
| vibrato (frequency) | 0.15 | 5–8 |
| codec: ogg (vorbis/opus) or mp3, one codec only | 0.45 | bitrate 4k–16k |

### Model
- HiFi++ generator: SpectralUNet → Upsampler (HiFi-GAN generator) → WaveUNet → SpectralMaskNet.
- WavLM-large's last transformer hidden state is **concatenated** (not added) with the SpectralUNet output and fed to the Upsampler.
- An Upsample WaveUNet at the end turns 16 kHz input into 48 kHz output.
- About 454M parameters in total, about 358M of them WavLM.

#### Module details (App. D.3, Table 9)
- Building block: residual block = conv → LeakyReLU with an additive skip, weight norm (no BatchNorm). Kernel 3 in 2D UNets, 5 in 1D UNets. "Depth" = residual blocks stacked per level.
- **SpectralUNet**: input 80-bin mel [B, 80, T] plus positional encoding. 2D UNet, 5 levels, channels [16, 32, 64, 128, 256], depth 4. Extra convs map [B, 16, W, T] → [B, 1, W, T] → [B, 512, T].
- **WavLM conditioning**: WavLM-large last transformer hidden state (1024 ch, 50 Hz), nearest-neighbour interpolated to length T, concatenated → 1536 ch → residual block (kernel 3) → 1×1 conv + LeakyReLU → 512 ch → Upsampler.
- **HiFi Upsampler** (Kong 2020 HiFi-GAN vocoder generator): 4 layers, upsample rates [8, 8, 2, 2], kernels [16, 16, 4, 4], channels [512, 256, 128, 64], resblock kernels [3, 7, 11], dilations (1, 3, 5) each.
- **WaveUNet** (after Stoller 2018): 4 levels, channels [128, 128, 256, 512], depth 4. Input = raw input waveform concatenated with the Upsampler output (residual path).
- **SpectralMaskNet**: channel-wise STFT → magnitude and phase. Magnitude goes through a 2D UNet, channels [64, 128, 256, 512], depth 1 (softplus mask per Fig. 2). Recombined with phase, inverse STFT. Output = the 16 kHz model's output.
- **Upsample WaveUNet** (stage 3 only): 5 levels, channels [128, 128, 128, 128, 256], depth 3, each level downsamples ×4, extra ×3 upsampling block, 512-feature output head → 48 kHz.
- **MS-STFT discriminators**: 5 of them. At 48 kHz, n_fft = win = [4096, 2048, 1024, 512, 256], hop = [1024, 512, 256, 128, 64]. At 16 kHz all values are halved. Implementation follows EnCodec.

#### Training hyperparameters (App. D.3)
- 8× Nvidia P40, effective batch 32, AdamW.
- Stage 1: lr 2e-4, betas (0.8, 0.99), exponential decay 0.996 every 200 iterations, 100k iterations.
- Stage 2: generator lr 2e-4, betas (0.8, 0.99), decay 0.995. Discriminators lr 2e-4, betas (0.5, 0.999), decay 0.995. 2 discriminator steps per generator step, 30k generator iterations, 2k-iteration linear generator warm-up.
- Stage 3: same settings, 40k generator iterations.
- Ablation model (App. E.2): about 22M parameters, 500k steps at batch 12 on 2× P40.
- Wall-clock training time is not reported.

#### Not specified in the paper
Checked against Sec. 4 and App. D (2026-11-14). The HiFi++ code answers some of these for HiFi++ only (16 kHz speech), not for FINALLY.
- Mel parameters (n_fft, hop, frequency range), which set T. For reference, the HiFi++ mirror computes the SpectralUNet input as `mel_spectrogram(x, 1024, 80, 16000, 256, 1024, 0, 8000)`: n_fft 1024, 80 mels, 16 kHz, hop 256, win 1024, fmin 0, fmax 8000 (`models/hifi.py` line 237, ishine/hifi_plusplus HEAD, checked 2026-11-18). The unofficial inverse-ai FINALLY reimplementation uses the same values; that is their choice, not the paper's.
- STFT parameters for SpectralMaskNet and for the L1 term in LMOS.
- Training segment length.
- Downsampling factors of the 16 kHz WaveUNet.
- Whether WavLM is frozen or fine-tuned.
- Positional encoding type.
- Noise SNR range.
- Degradation order: Sec. 4.2 applies effects after the noise mix, App. D.2 applies them before.

#### Speech-specific parts (adaptation gaps for music)
- WavLM is used twice: as generator conditioning (transformer output) and inside LMOS (conv-encoder features). Both are speech-trained. MERT is the candidate replacement. MERT-v1 (verified, HF model card `m-a-p/MERT-v1-95M`; `preprocessor_config.json` sampling_rate 24000): 24 kHz input, 75 Hz features (vs. WavLM's 16 kHz / 50 Hz). 95M = 12 layers × 768 dim, 330M = 24 layers × 1024 dim. Weights CC BY-NC 4.0. This changes the interpolation and concatenation shapes (768 + 512 channels for 95M). At 24 kHz, MERT features see nothing above 12 kHz.
- The HF loss (UTMOS + PESQ) is speech-only. It has no known differentiable music equivalent (from memory, unverified).
- The 16 → 48 kHz design (×3 block) doesn't match 44.1 kHz data.
- The 80-bin mel at 16 kHz input drops everything above 8 kHz, where music has a lot of content.

### Losses
- **LMOS** = 100·‖φ(y) − φ(ŷ)‖² + ‖|STFT(y)| − |STFT(ŷ)|‖₁, where φ = WavLM *convolutional encoder* features. These worked better than transformer-layer features.
- Generator loss terms: LMOS, **LS-GAN** adversarial, **feature matching**, and (stage 3 only) **human-feedback** loss (−20·UTMOS − 2·PESQ, differentiable).
- Discriminator: LS-GAN loss, 5 MS-STFT discriminators.
  - Window lengths [2048, 1024, 512, 256, 128] in stage 2.
  - Window lengths [4096, 2048, 1024, 512, 256] in stage 3.
- Discriminators score single signals. They are **not** conditional (no input+output pairs, unlike pix2pix).

### Training stages
1. FINALLY-16 (no upsampler), 16 kHz, LibriTTS-R, LMOS regression only. This gives the generator a good starting point before adversarial training.
2. Adversarial training with MS-STFT discriminators plus LMOS. The generator learning rate warms up. Weights: λ_GAN = 0.4, λ_FM = 20, λ_LMOS = 20.
3. Attach the upsampler. Train at 48 kHz on DAPS (subsampled to 16 kHz input, with distortions). Discriminators are re-initialized. Weights: λ_GAN = 5, λ_FM = 15, λ_LMOS = 0.5, plus the HF loss.

#### Why stages, and what regression alone gives (VERIFIED, read 2026-11-18)
- Stage 1's stated purpose: "to provide the generator with a better initialization before adversarial training" (Sec. 4.2). Stages 1–2 "concentrate on restoring the original speech content"; stage 3 on "aesthetic perception". The split follows the data: LibriTTS-R has many samples but limited quality, DAPS is high quality but small (Sec. 4.2).
- After regression-only training, "the enhanced audio typically displayed artefacts", so no MOS was run after stage 1 (App. E.2).
- Regression-only loss ablation on the ~22M model, 500k steps, batch 12 (App. E.2, Table 11, UTMOS): MS-STFT (multi-resolution STFT, Défossez 2020) 2.54, RecLoss (multi-resolution mel L1+L2, Défossez 2023) 2.53, LMOS 3.43. **L1Spec "did not converge"**; L1Spec is Kong et al. 2020's mel-spectrogram loss (Sec. 6.3, App. E.2), not L1 on STFT magnitudes. The paper gives no detail on what non-convergence looked like.
- In stage 2, dropping the regression loss: MOS 3.71 vs 4.20 with LMOS (Table 4, VoxCeleb).
- Vocoding with a HiFi-GAN V1 generator (Kong 2020), regression only: spectrogram-feature MSE MOS 1.78, waveform "Failed", LMOS 4.21 vs adversarial 4.65 (Table 1, Table 6, App. B.3).
- Why HiFi++: the paper gives no explicit comparison. It says "Our method is based on HiFi++" (Sec. 4.1); Pavel Andreev is first author of HiFi++ and corresponding author of FINALLY (author lists). Related work contrasts Su et al.'s HiFi-GAN speech enhancer, a full-resolution feed-forward WaveNet with "slow training and inference", with FINALLY being "much more efficient" (Sec. 5). Sec. 2 argues GANs seek the main mode, which suits enhancement, and diffusion is costly at inference.

## HiFi++ (VERIFIED from arXiv 2203.13086v4, read 2026-11-18)
- Idea: GAN vocoders (HiFi-GAN, Kong 2020) are fast and high quality, so adapt the HiFi-GAN generator (V2) to bandwidth extension and speech enhancement by adding SpectralUNet (2D preprocessing of the mel), WaveUNet (time-domain postprocessing that "merges the predicted waveform with the source one") and SpectralMaskNet (frequency-domain masking that "does not change phases") (Sec. 3.1).
- Loss: LS-GAN + feature matching (λ 2) + mel-spectrogram L1 (λ 45), 3 discriminators (Sec. 3.2).
- Size: 1.7M parameters, 2.8 GMACs, vs Demucs 60.8M / 38.1 G and VoiceFixer 122.1M on VCTK-DEMAND (Table 2). Module sizes in Fig. 1: 487.8k, 891.5k, 238.2k, 102.5k.
- Ablation (Table 3, MOS, size-matched): removing WaveUNet or SpectralMaskNet hurts both tasks (SE 4.27 → 4.19 / 4.17); removing SpectralUNet has no effect on SE (4.26) and a small one on BWE; vanilla HiFi generator on mel only: SE 4.17.
- On mel-only models: VoiceFixer "takes as input only mel-spectrogram, thus, it misses parts of the input signal" and scores poorly on SI-SDR/STOI/PESQ; HiFi++ "explicitly uses raw signal waveform as model inputs" (Sec. 4.4).
- Data: VCTK (BWE, 16 kHz targets) and VCTK-DEMAND (SE). Speech only.

### Evaluation
- Real VoxCeleb clips with no clean reference, so they used reference-free metrics: UTMOS, DNSMOS, WV-MOS.
- Simulated UNIVERSE validation set and VCTK-DEMAND.
- Human MOS tests, and PhER/WER to check for hallucinated content.

### Code and models referenced
- HiFi++: https://github.com/SamsungLabs/hifi_plusplus. This returned 404 on 2026-11-08 and 2026-11-18. The mirror `ishine/hifi_plusplus` (CC BY-NC 4.0) is very likely a faithful copy: all 4 commits are by the HiFi++ first author, matching the official repo's commit count in a 2024 Wayback snapshot. It has no training config. The official pretrained weights (a GitHub release) were not found anywhere.
- FINALLY (unofficial): [inverse-ai/FINALLY-Speech-Enhancement](https://github.com/inverse-ai/FINALLY-Speech-Enhancement) has stage 1–3 training configs and code but **no license** (readable as a reference, not reusable code). No official FINALLY code or weights exist.
- MS-STFT discriminators: https://github.com/facebookresearch/encodec
- WavLM-large: https://huggingface.co/microsoft/wavlm-large

Licenses: see the README.

## DAPS (VERIFIED via Hugging Face dataset card, except where noted)

- DAPS (Device and Produced Speech), Mysore, Adobe Research. Cite: G. J. Mysore, IEEE Signal Processing Letters, vol. 22, no. 8, 2015.
- Aligned **studio recordings** plus **the same speech re-recorded on consumer devices (tablet, smartphone) in real rooms**, so it is real paired data.
- License: **CC BY-NC 4.0**.
- Versions (VERIFIED via a search snippet of the `corvj/daps` HF README, 2026-11-08; the Mysore paper itself was not read):
  - `cleanraw`: original studio recording, including breaths and mouth sounds.
  - `clean`: cleanraw with most non-speech sounds removed by a sound engineer. **No EQ or compression.** FINALLY Sec. 4.2 names "DAPS-clean" (VERIFIED from the paper).
  - `produced`: clean plus EQ and compression. The final studio version. FINALLY did **not** use it.
  - 12 device × environment versions (VERIFIED, Zenodo record 4660670).
- Hugging Face copy: `corvj/daps`. It uses an old loading script, so the web viewer may not work.
- For this project DAPS is mainly a **template** for building a real paired dataset later.
