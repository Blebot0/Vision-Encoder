# Project Context — Vision-Encoder-Proposal

> Snapshot of repo state as of **2026-10-26**. Last commit: `fafb06d` Initial commit of the CSCE 689 vision-encoder proposal, on `main`.
> Remote: `git@github.com:Blebot0/Vision-Encoder-Proposal.git`.

---

## 1. What this project is

CSCE 689 class project (Fall 2026): hold the readout fixed and compare four frozen public encoders. The proposal is `assets/proposal.pdf`, built from `assets/proposal.tex`, `assets/body.tex`, and `assets/main.bib`. Compile from `assets/` so `figures/method_tight.png` resolves.

The question is whether published encoder gaps remain when the same small head is trained separately on each frozen checkpoint. The deliverable is a comparison protocol, a class report, public code, and a demo. Timeline in `assets/body.tex`: Oct 13 to Dec 7. Weeks 1–2 wrappers and data. Weeks 3–4 reconstruction, then retrieval. Weeks 5–7 segmentation, tables, and the demo. Week 8 the report, using CSV numbers only.

A blurry CLIP or DINOv2 reconstruction is expected. Those encoders are not invertible. Domain shift is the comparison that matters. The head stays small so the measurement is of the encoder.

Open tasks are in `TODO.md`.

---

## 2. Directory map

| Path | Purpose |
|---|---|
| `assets/proposal.tex` | Proposal driver. Inputs `body.tex` and `main.bib`. |
| `assets/body.tex` | Proposal text. Includes `figures/method_tight.png`. |
| `assets/main.bib` | Bibliography. |
| `assets/proposal.pdf` | Built proposal. |
| `assets/figures/method.png` | Full method figure written by the script. |
| `assets/figures/method_tight.png` | Crop included in the proposal. |
| `assets/build_method_figure.py` | Draws `figures/method.png`. Font path is macOS-only. |
| `.cursor/skills/{catch-up,update,wrap-up}/SKILL.md` | Session handoff skills. Gitignored. |
| `.gitignore` | LaTeX auxiliaries, `__pycache__`, `.cursor/skills/`, `venv/`, `.tmp/`, `.pip-cache/`, `.torch/`, `.cache/`, raw data, feature caches, checkpoints, Slurm logs, qualitative images. |
| `src/encoders.py` | Frozen CLIP, DINOv2, MAE, and SD-VAE. Each returns its native map. |
| `src/data/manifest.py` | Builds and checks the eight 400/100 manifests. |
| `src/data/datasets.py` | Loads 224 RGB and nearest-neighbor masks from a manifest row. |
| `src/cache.py` | Writes pre-adapter float32 maps to `data/cache/<encoder>/<dataset>/<image_id>.pt`. |
| `src/heads.py` | Per-task adapter and heads. |
| `src/losses.py`, `src/metrics.py` | Reconstruction, retrieval, and segmentation objectives and scores. |
| `src/train.py` | AdamW training for one cell, then one CSV from the last epoch. |
| `src/evaluate.py` | The only results writer. Efficiency timing is not implemented. |
| `src/smoke.py`, `scripts/smoke.slurm` | One-batch smoke test. |
| `requirements.txt` | Pinned stack for module `Python/3.11.5`. Installed into `./venv` on a GPU node. Pillow is 12.3.0. NumPy is 2.4.6. |
| `scripts/train.slurm` | One RTX 6000 job. Preamble matches `refresh_sft.slurm` in the bias-mitigation repo, with `--gres=gpu:rtx:1`. Args: task, encoder, dataset. Login is `hf auth login` from the token file. `TORCH_HOME` is on scratch. |
| `data/manifests/` | Eight committed 400/100 manifests plus count files. |
| `data/raw/`, `data/cache/` | The 6,000 manifest images, and pre-adapter feature caches. Untracked. |
| `results/{reconstruction,retrieval,segmentation,efficiency}/` | Result CSVs. None written yet. Qualitative PNGs under `results/qualitative/` are untracked. |
| `checkpoints/`, `logs/` | Trained heads and Slurm logs. Untracked. |
| `session.md`, `TODO.md`, `PROJECT_CONTEXT.md`, `RESULTS.md` | Handoff files for the skills. |

The venv marker `venv/.requirements-installed` exists, so Slurm skips pip. The login node cannot import that venv. GPU work goes through Slurm.

---

## 3. Experiment definition

Encoders, all frozen:

| Short name | Checkpoint |
|---|---|
| CLIP | `openai/clip-vit-base-patch16` |
| DINOv2 | `facebook/dinov2-base` |
| MAE | `facebook/vit-mae-base` |
| SD-VAE | encoder of `stabilityai/sd-vae-ft-mse` |

Each wrapper returns its native map: CLIP and MAE `(B, 768, 14, 14)`, DINOv2 `(B, 768, 16, 16)`, SD-VAE posterior mean `(B, 4, 28, 28)`. A trained `1×1` then maps channels to 256 and bilinear interpolation resizes the grid to `16×16`. The trunk after the adapter is the same for every encoder. Weights are separate per encoder and per task. MAE runs with `mask_ratio` 0 and identity noise so the patch order is not shuffled. SD-VAE uses the posterior mean, with no sampling and no `0.18215` scale.

| Task | Head | Loss / readout | Datasets |
|---|---|---|---|
| Reconstruction | Short upsample stack, no skips | L1 + 0.1 LPIPS | All eight |
| Retrieval | Cached L2-normalized global vector | 5-NN, Recall@5, linear probe | All eight |
| Segmentation | Reconstruction trunk, then a 1×1 classifier | Cross-entropy plus one minus mean Dice; report mIoU and Dice | Pets, VOC, CelebAMask, Kvasir |

Also record FPS and peak VRAM. Split for every domain: 500 images, 400 train / 100 test, seed 42.

Datasets with reconstruction and retrieval only: Imagenette, Food-101, EuroSAT, QuickDraw. Datasets that also get segmentation: Pets, VOC, CelebAMask, Kvasir.

GPU target is a 24GB-class card. Training goes through Slurm. Shape check `20299450` passed on `r002`. Smoke test `20299794` passed on `r001`. No result CSV has been written. The recipe is AdamW, learning rate `1e-3`, weight decay `1e-4`, batch 32, 40 epochs, seed 42, no augmentation, last epoch only.

---

## 4. Known issues

- `assets/build_method_figure.py` loads Arial from `/System/Library/Fonts/Supplemental`. That path does not exist on this Linux host.
- `RESULTS.md` has no numbers. No CSV has been written. The smoke losses are not report metrics.
- Project 229925 on `/scratch` allows 250,000 files. A full feature cache is 16,000 files. Only 32 CLIP Imagenette maps exist. Check `lfs quota -p 229925` before a large cache. `lfs quota -u` prints a zero block limit and is not the enforcing quota.
- `./venv/bin/python` cannot run on the login node. Do not `module load` there. `src/evaluate.py` exits if asked to time efficiency; that measurement is still open.
- `squeue -u $USER` currently lists `20295846` `refresh_llama_exp8` for `/scratch/user/keshav-kapur/LLMs-Exploratory-Bias-Mitigation`. It is not a job for this repo.

---

## 5. Open tasks

See `TODO.md`.
