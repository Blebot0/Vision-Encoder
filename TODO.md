# TODO

Task checklist for the vision-encoder comparison. Context lives in `PROJECT_CONTEXT.md`, results in `RESULTS.md`, session handoff in `session.md`.

Conventions: `- [ ]` open · `- [x]` done (add the date) · move finished items to **Done** · new items go under the right priority with a one-line reason.

The outline below is the work plan. Locked decisions are dated 2026-10-26. Every training cell uses the same head architecture, the same recipe, and the same images. Separate weights per encoder and per task.

---

## Locked decisions (2026-10-26)

- **Shared input.** Resize every image to 224×224 RGB. QuickDraw bitmaps are grayscale; repeat the channel to 3. Masks use nearest-neighbor resize to 224×224.
- **Native encoder preprocessing.** After the shared resize, apply each checkpoint's own normalization. CLIP uses its image mean and std. DINOv2 and MAE use ImageNet mean and std. SD-VAE maps RGB from `[0, 1]` to `[-1, 1]`. The reconstruction target is the shared RGB image mapped to `[-1, 1]`, so the loss does not depend on which normalization the encoder saw.
- **Frozen checkpoints.** `openai/clip-vit-base-patch16` (ViT-B/16, patch tokens `14×14×768`). `facebook/dinov2-base` (ViT-B/14, patch tokens `16×16×768`). `facebook/vit-mae-base` (ViT-B/16, full unmasked patch tokens `14×14×768`). Encoder of `stabilityai/sd-vae-ft-mse` (kl-f8, posterior mean `28×28×4`, no diffusion scaling factor, no sampling).
- **Adapter.** A trained `1×1` conv maps native channels to 256, then bilinear interpolation resizes the grid to `16×16`. DINOv2's grid is already `16×16`. Run the same op anyway. Each task gets its own adapter. The trunk after the adapter is identical for every encoder.
- **Separate weights per task.** Reconstruction trains its adapter and upsample trunk from scratch. Segmentation copies that architecture, adds a `1×1` classifier, and also starts from scratch. Retrieval trains its own adapter jointly with a linear probe. 5-NN and Recall@5 use the trained retrieval adapter and do not add another set of weights.
- **Reconstruction head.** No skips. `Conv2d 256→256`, then four `ConvTranspose2d` stride-2 layers (`256→128→64→32→16`, kernel 4, padding 1) taking `16×16` to `256×256`, bilinear resize to `224×224`, `Conv2d 16→3`, tanh. Loss is L1 plus `0.1` LPIPS on `[-1, 1]` tensors. LPIPS backbone is AlexNet.
- **Retrieval vector.** Mean-pool the `16×16×256` retrieval map, L2-normalize, and cache it. Neighbors are cosine neighbors in the train cache. Query is the test image.
- **Retrieval labels.** Imagenette, Food-101, EuroSAT, QuickDraw, and Pets use the image class (Pets uses the 37 breeds, not the binary mask). VOC uses the foreground class with the largest pixel count, ignoring background `0` and void `255`. CelebAMask-HQ joins the official CelebA `Male` attribute by filename, because the largest face part is almost always skin. Kvasir-SEG is a single class, `polyp`. Record that in `label_note`.
- **Segmentation labels.** Pets: pet versus background. Official trimap codes, confirmed 2026-10-26, are 1 pet, 2 background, 3 border. Remap to 1 pet, 0 background, and 3 to ignore index `255`. VOC 2012: 21 classes including background, ignore `255`. CelebAMask-HQ: official face-part ids `0–18`. Kvasir-SEG: polyp versus background, threshold `>127` after a grayscale resize.
- **Segmentation loss.** Cross-entropy plus one minus multi-class mean Dice, so minimizing the sum matches the mask. Ignore index `255` is out of both terms. The `1×1` output count equals the dataset's class count.
- **Split.** 500 images, 400 train / 100 test, seed 42, one committed manifest per dataset. Stratify across classes. Food-101 has 101 classes and only 100 test slots, so one class, chosen by seed 42, is train-only and the other 100 classes have one test image. QuickDraw uses these 10 classes, 50 images each: airplane, apple, bicycle, bird, car, cat, dog, fish, flower, house. Kvasir-SEG has one class, so the draw is a plain seed-42 sample. VOC and CelebAMask must still place every segmentation class in both splits.
- **Recipe.** AdamW, learning rate `1e-3`, weight decay `1e-4`, batch size 32, 40 epochs, seed 42, no augmentation. There is no held-out validation split. Train all 40 epochs and evaluate the last epoch once. Do not pick a checkpoint by test score.
- **Demo.** A Gradio app and a static page of test-set examples.
- **Numbers.** The report copies metrics from `results/` CSVs only.

---

## P2 — Fill every planned cell, then the demo and the report

### Reconstruction (32 runs)

Train from the cached native map. New adapter and trunk every cell. Last epoch only. Write the CSV columns `l1, lpips`.

- [ ] **Recon CLIP × Imagenette.**
- [ ] **Recon CLIP × Food-101.**
- [ ] **Recon CLIP × EuroSAT.**
- [ ] **Recon CLIP × QuickDraw.**
- [ ] **Recon CLIP × Pets.**
- [ ] **Recon CLIP × VOC.**
- [ ] **Recon CLIP × CelebAMask.**
- [ ] **Recon CLIP × Kvasir.**
- [ ] **Recon DINOv2 × Imagenette.**
- [ ] **Recon DINOv2 × Food-101.**
- [ ] **Recon DINOv2 × EuroSAT.**
- [ ] **Recon DINOv2 × QuickDraw.**
- [ ] **Recon DINOv2 × Pets.**
- [ ] **Recon DINOv2 × VOC.**
- [ ] **Recon DINOv2 × CelebAMask.**
- [ ] **Recon DINOv2 × Kvasir.**
- [ ] **Recon MAE × Imagenette.**
- [ ] **Recon MAE × Food-101.**
- [ ] **Recon MAE × EuroSAT.**
- [ ] **Recon MAE × QuickDraw.**
- [ ] **Recon MAE × Pets.**
- [ ] **Recon MAE × VOC.**
- [ ] **Recon MAE × CelebAMask.**
- [ ] **Recon MAE × Kvasir.**
- [ ] **Recon SD-VAE × Imagenette.**
- [ ] **Recon SD-VAE × Food-101.**
- [ ] **Recon SD-VAE × EuroSAT.**
- [ ] **Recon SD-VAE × QuickDraw.**
- [ ] **Recon SD-VAE × Pets.**
- [ ] **Recon SD-VAE × VOC.**
- [ ] **Recon SD-VAE × CelebAMask.**
- [ ] **Recon SD-VAE × Kvasir.**

### Retrieval (32 runs)

Train a fresh retrieval adapter and linear probe with cross-entropy on the train labels. Then freeze them and score 5-NN, Recall@5, and linear-probe accuracy on the test set. CSV columns `knn_acc, recall_at_5, linear_probe_acc, label_note`.

- [ ] **Retrieval CLIP × Imagenette.**
- [ ] **Retrieval CLIP × Food-101.**
- [ ] **Retrieval CLIP × EuroSAT.**
- [ ] **Retrieval CLIP × QuickDraw.**
- [ ] **Retrieval CLIP × Pets.** Breed is the label.
- [ ] **Retrieval CLIP × VOC.** Dominant foreground class is the label.
- [ ] **Retrieval CLIP × CelebAMask.** `Male` is the label.
- [ ] **Retrieval CLIP × Kvasir.** Constant `polyp` label. Set `label_note`.
- [ ] **Retrieval DINOv2 × Imagenette.**
- [ ] **Retrieval DINOv2 × Food-101.**
- [ ] **Retrieval DINOv2 × EuroSAT.**
- [ ] **Retrieval DINOv2 × QuickDraw.**
- [ ] **Retrieval DINOv2 × Pets.**
- [ ] **Retrieval DINOv2 × VOC.**
- [ ] **Retrieval DINOv2 × CelebAMask.**
- [ ] **Retrieval DINOv2 × Kvasir.**
- [ ] **Retrieval MAE × Imagenette.**
- [ ] **Retrieval MAE × Food-101.**
- [ ] **Retrieval MAE × EuroSAT.**
- [ ] **Retrieval MAE × QuickDraw.**
- [ ] **Retrieval MAE × Pets.**
- [ ] **Retrieval MAE × VOC.**
- [ ] **Retrieval MAE × CelebAMask.**
- [ ] **Retrieval MAE × Kvasir.**
- [ ] **Retrieval SD-VAE × Imagenette.**
- [ ] **Retrieval SD-VAE × Food-101.**
- [ ] **Retrieval SD-VAE × EuroSAT.**
- [ ] **Retrieval SD-VAE × QuickDraw.**
- [ ] **Retrieval SD-VAE × Pets.**
- [ ] **Retrieval SD-VAE × VOC.**
- [ ] **Retrieval SD-VAE × CelebAMask.**
- [ ] **Retrieval SD-VAE × Kvasir.**

### Segmentation (16 runs)

Fresh adapter, fresh reconstruction trunk, and a new `1×1`. Score mIoU and Dice on the test masks. CSV columns `miou, dice`.

- [ ] **Seg CLIP × Pets.** Border pixels are ignore index `255`.
- [ ] **Seg CLIP × VOC.**
- [ ] **Seg CLIP × CelebAMask.**
- [ ] **Seg CLIP × Kvasir.**
- [ ] **Seg DINOv2 × Pets.**
- [ ] **Seg DINOv2 × VOC.**
- [ ] **Seg DINOv2 × CelebAMask.**
- [ ] **Seg DINOv2 × Kvasir.**
- [ ] **Seg MAE × Pets.**
- [ ] **Seg MAE × VOC.**
- [ ] **Seg MAE × CelebAMask.**
- [ ] **Seg MAE × Kvasir.**
- [ ] **Seg SD-VAE × Pets.**
- [ ] **Seg SD-VAE × VOC.**
- [ ] **Seg SD-VAE × CelebAMask.**
- [ ] **Seg SD-VAE × Kvasir.**

### Efficiency, tables, demo, report

- [ ] **Measure FPS and peak VRAM.** One Slurm job per encoder, batch size 1, 224×224, 50 warmup steps and 50 timed steps. Time the frozen encoder alone and the encoder plus each head. Reset `torch.cuda.max_memory_allocated` before the timed window. Write `results/efficiency/<encoder>.csv`.
- [ ] **Save qualitative test images during evaluation.** For every reconstruction and segmentation CSV, also write the matching prediction PNGs under `results/qualitative/<task>/<encoder>__<dataset>/`. Retrieval writes the five neighbor ids into the CSV.
- [ ] **Fill `RESULTS.md` from the CSVs.** Replace `—` only where a CSV exists. Keep the CSV precision. Bold the best value in each dataset column using the directions already in that file. List the source path under the table. Leave Kvasir retrieval unbolded if `label_note=constant_class`, and say why.
- [ ] **Build the static demo page.** `src/make_static_demo.py` takes the first test image of each dataset under seed 42 and writes a page with the input, four reconstructions, the segmentation masks on Pets, VOC, CelebAMask, and Kvasir, and the five retrieval neighbors.
- [ ] **Build the Gradio demo.** `src/demo_gradio.py` takes an uploaded image, runs all four frozen encoders and the trained heads, and shows reconstruction, the segmentation mask for a chosen seg dataset's head, and the top-5 neighbors from that dataset's train cache.
- [ ] **Write the class report from the CSVs and the static page.** State the fixed-readout question, the protocol in the locked decisions, and the tables. Treat a blurry CLIP or DINOv2 reconstruction as the expected non-invertible case. State the Food-101 test-coverage limit, the Kvasir constant retrieval label, and the CelebA `Male` retrieval label. Deadline Dec 7.

---

## P3 — Hygiene

- [ ] **Make `assets/build_method_figure.py` runnable on this Linux host.** It loads Arial from `/System/Library/Fonts/Supplemental`, which is a macOS path.
- [ ] **Add a short root README for the public code.** Point at the manifests, the Slurm entry point, the CSV layout, and the two demos. Do not paste metrics into the README; point at `RESULTS.md`.
- [ ] **Keep secrets out of the repo.** Checkpoint downloads may read a Hugging Face token from a file path. Scripts may contain that path. They must not contain the token.

---

## Done

- [x] 2026-10-26 — Cached all 16,000 native maps, 500 per encoder and dataset, under `data/cache/`. The first save wrote each whole batch into every file. Job `20300385` rewrote 15,968 of them to a single map; the 32 smoke-test files were already single maps. New saves clone the slice before `torch.save`.
- [x] 2026-10-26 — P1 stack is in place and the smoke test passed. `src/cache.py` writes pre-adapter float32 maps and skips a file whose shape already matches. `src/heads.py` has a per-task adapter, the reconstruction trunk ending in tanh, the segmentation trunk ending in `K` logits, and the retrieval pool plus linear probe. Segmentation loss is cross-entropy plus one minus mean Dice, with ignore index 255 out of both; Pets trimap codes are remapped from 1 pet / 2 background / 3 border. `src/evaluate.py` is the only results writer. Job `20299794` on an RTX 6000 cached 32 CLIP Imagenette maps, then overfit one batch for 20 steps: reconstruction loss fell from 0.649 to 0.344 and the linear-probe loss fell from 2.319 to about 0. The job asserted reconstruction `(4, 3, 224, 224)` and the pooled vector `(4, 256)` before printing `smoke ok`.
- [x] 2026-10-26 — Froze the four encoders in `src/encoders.py`. On an RTX 6000, `python -m src.encoders` returned CLIP `(2, 768, 14, 14)`, DINOv2 `(2, 768, 16, 16)`, MAE `(2, 768, 14, 14)`, and SD-VAE `(2, 4, 28, 28)`. Pillow is pinned to 12.3.0 because Gradio 6.30 rejects Pillow 13. Slurm logs in with `hf auth login`.
- [x] 2026-10-26 — Downloaded all eight datasets and wrote `data/manifests/<dataset>.csv` plus `_counts.txt`. Each header records the source URL. `python -m src.data.manifest check` passed for every dataset (400/100, seed 42). Food-101's train-only class is `fried_rice`. The scratch quota cannot hold a full archive and a full extract together, so Food-101 and EuroSAT keep a seed-42 sample of each class, VOC keeps the official segmentation train list, and CelebAMask keeps the 500-image repair of the full 30k index (`data/raw/celebamask/fixed_split.txt`). `scripts/download_raw.sh` now extracts one dataset at a time and skips a dataset whose manifest already exists.
- [x] 2026-10-26 — Pinned `requirements.txt` for Grace Python 3.11.5. NumPy stays at 2.4.6 because 2.5 requires Python 3.12. The venv is created on a GPU node, not the login node.
- [x] 2026-10-26 — Added `scripts/train.slurm`, using the preamble from `LLMs-Exploratory-Bias-Mitigation/script/Fine-Tuning/refresh_sft.slurm` (`WebProxy`, `GCCcore/13.2.0`, `Python/3.11.5`, `FFmpeg/6.0`, `./venv`, `HF_HOME`, `hf auth login` from the token file). `TORCH_HOME` is on scratch so LPIPS does not write into the home directory. GRES is `gpu:rtx:1` because this project needs a 24GB Quadro RTX 6000.
- [x] 2026-10-26 — Added the repo layout under `src/`, `scripts/`, `data/`, `results/`, `checkpoints/`, and `logs/`. Caches, raw downloads, checkpoints, Slurm logs, and qualitative images stay untracked. Manifests and result CSVs stay tracked.
- [x] 2026-10-26 — Locked the training protocol: separate weights per task, native segmentation labels, stratified 500-image manifests, Gradio plus a static demo.
- [x] 2026-10-26 — Created `session.md`, `TODO.md`, `PROJECT_CONTEXT.md`, and `RESULTS.md` so catch-up, update, and wrap-up have a handoff.
- [x] 2026-10-26 — Moved the proposal, figures, and `build_method_figure.py` into `assets/`.
- [x] 2026-10-26 — Rewrote catch-up, update, and wrap-up for this repo and gitignored `.cursor/skills/`.
