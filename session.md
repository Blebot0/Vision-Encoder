# Session Handoff

Read at the start of a session (`catch-up`), checkpointed mid-session (`update`), rewritten at the end (`wrap-up`).
Companion files: `TODO.md` (tasks), `PROJECT_CONTEXT.md` (repo state), `RESULTS.md` (CSV results).

---

## Current state

- **Last session:** 2026-10-26
- **Focus:** P1 is done. The next block is the 80-cell grid, starting with the remaining feature caches.
- **Jobs in flight:** none for this repo. `20299450` (`encoder_shapes`) and `20299794` (`encoder_smoke`) completed. Leave `20295846` `refresh_llama_exp8` alone. It belongs to LLMs-Exploratory-Bias-Mitigation. Logs for the smoke job: `logs/encoder_smoke.20299794.out` and `logs/encoder_smoke.20299794.err`.
- **Uncommitted work:**
  - Staged moves into `assets/`: `proposal.tex`, `body.tex`, `main.bib`, `proposal.pdf`, `figures/method.png`, `figures/method_tight.png`, `build_method_figure.py`
  - Modified: `.gitignore` (skills, `venv/`, `.tmp/`, `.pip-cache/`, `.torch/`, `.cache/`, raw data, caches, checkpoints, logs, qualitative images)
  - New and untracked: `src/`, `scripts/`, `requirements.txt`, `data/` (manifests plus the 6,000 raw images), `session.md`, `TODO.md`, `PROJECT_CONTEXT.md`, `RESULTS.md`
  - Untracked and meant to stay that way: `venv/`, `data/cache/` (32 CLIP Imagenette maps), `checkpoints/`, `logs/`, `.torch/`
- **Next up:** cache the remaining native maps without crossing the 250,000-file quota, then run the training cells through `scripts/train.slurm`.

## Open questions / decisions pending

- None.

---

## Session log (newest first)

### 2026-10-26
- Rewrote `.cursor/skills/catch-up`, `update`, and `wrap-up` for this repo. They use `session.md`, `TODO.md`, `PROJECT_CONTEXT.md`, and `RESULTS.md`. `.cursor/skills/` is listed in `.gitignore`.
- Moved the proposal, figures, and `build_method_figure.py` into `assets/`. The script writes `assets/figures/method.png`.
- Created the four handoff files.
- Pinned `requirements.txt` and installed `./venv` on a GPU node. Pillow is 12.3.0. NumPy is 2.4.6. `scripts/train.slurm` follows the bias-mitigation preamble and logs in with `hf auth login` from the token file.
- Wrote all eight manifests under `data/manifests/`. `python -m src.data.manifest check` passed. Food-101's train-only class is `fried_rice`. Non-manifest raw files were deleted to free inodes. The 6,000 manifest paths are present.
- Froze the four encoders. Job `20299450` on `r002` passed: CLIP `(2, 768, 14, 14)`, DINOv2 `(2, 768, 16, 16)`, MAE `(2, 768, 14, 14)`, SD-VAE `(2, 4, 28, 28)`. Log: `logs/encoder_shapes.20299450.out`.
- Implemented cache, heads, losses, metrics, the CSV writer, and the trainer. Pets trimap codes are 1 pet, 2 background, 3 border. Segmentation loss minimizes cross-entropy plus one minus mean Dice.
- Smoke jobs `20299745` and `20299770` failed on unit tests and were fixed. Job `20299794` on `r001` completed in 3m34s: 32 CLIP Imagenette maps, reconstruction loss 0.649 to 0.344, probe loss 2.319 to about 0, shapes `(4, 3, 224, 224)` and `(4, 256)`. No result CSV was written. `RESULTS.md` stays empty.
