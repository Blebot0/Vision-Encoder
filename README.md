# What Does a Vision Encoder Actually Learn?

CSCE 689 comparison of four frozen encoders. The same small head is trained separately on each encoder. The tasks are reconstruction, retrieval, and segmentation. Scores are copied from the result CSVs into [RESULTS.md](RESULTS.md). This file does not repeat those numbers.

The checkpoints are `openai/clip-vit-base-patch16`, `facebook/dinov2-base`, `facebook/vit-mae-base`, and the encoder of `stabilityai/sd-vae-ft-mse`.

## What the commands write


| Step             | Command                                                             | Output                                                                                     |
| ---------------- | ------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| Manifests        | `scripts/download_raw.sh`, then `python -m src.data.manifest check` | `data/manifests/<dataset>.csv`, 400 train and 100 test, seed 42                            |
| Feature cache    | `sbatch scripts/train.slurm cache <encoder> <dataset>`              | `data/cache/<encoder>/<dataset>/<image_id>.pt`                                             |
| Train one cell   | `sbatch scripts/train.slurm <task> <encoder> <dataset>`             | `checkpoints/<task>/<encoder>__<dataset>.pt` and `results/<task>/<encoder>__<dataset>.csv` |
| Efficiency       | `sbatch scripts/train.slurm efficiency <encoder>`                   | `results/efficiency/<encoder>.csv`                                                         |
| Test-set sheets  | `sbatch scripts/qualitative.slurm`                                  | `results/qualitative/<task>/<encoder>__<dataset>/sheet.png`                                |
| Interactive demo | `bash scripts/serve_demo.sh` | `results/demo/index.html` at `http://127.0.0.1:18760/` |


Encoders are `clip`, `dinov2`, `mae`, and `sdvae`. Datasets are `imagenette`, `food101`, `eurosat`, `quickdraw`, `pets`, `voc`, `celebamask`, and `kvasir`. Segmentation is only defined for `pets`, `voc`, `celebamask`, and `kvasir`. Reconstruction and retrieval use all eight.

CSV columns, in order: reconstruction is L1 then LPIPS; retrieval is 5-NN, Recall@5, then the linear probe; segmentation is mIoU then Dice. Efficiency is frames per second and peak VRAM. The retrieval file keeps that metric row, then one row per test image with five neighbor ids.

## Setup

GPU work runs through Slurm, not on the login node. The virtualenv is `./venv`, built from [requirements.txt](requirements.txt) with module `Python/3.11.5` on a GPU node. Do not install packages on the login node.

The training script is [scripts/train.slurm](scripts/train.slurm). It loads `WebProxy/0000`, `GCCcore/13.2.0`, `Python/3.11.5`, and `FFmpeg/6.0`, then activates `./venv`. It reads a Hugging Face token from a file into `HF_TOKEN`. Do not commit that file or paste the token into the repo. Logs go to `logs/<job-name>.<job-id>.out` and `.err`.

## Data

Manifests already in `data/manifests/` are left alone. To download anything that is missing:

```bash
scripts/download_raw.sh
python -m src.data.manifest check
```

`download_raw.sh` skips a dataset whose manifest CSV exists. Food-101, EuroSAT, VOC, and CelebAMask keep the seed-42 sample, not the full archive.

## Cache, training, and timing

One Slurm job is one cell. Examples:

```bash
sbatch --job-name=cache_clip_imagenette scripts/train.slurm cache clip imagenette
sbatch --job-name=recon_clip_imagenette scripts/train.slurm reconstruction clip imagenette
sbatch --job-name=retrieval_clip_imagenette scripts/train.slurm retrieval clip imagenette
sbatch --job-name=seg_clip_pets scripts/train.slurm segmentation clip pets
sbatch --job-name=efficiency_clip scripts/train.slurm efficiency clip
```

Training uses the last epoch only. A blurry CLIP or DINOv2 reconstruction is an expected readout, not a failed job. Copy finished cells into [RESULTS.md](RESULTS.md).

## Interactive demo

From the repo root:

```bash
bash scripts/serve_demo.sh
```

That script creates `./venv`, installs [requirements.txt](requirements.txt) into it, and serves the stored page in `results/demo/` at `http://127.0.0.1:18760/`. It does not read `data/raw`. A second run reuses the existing environment. `PORT=18761 bash scripts/serve_demo.sh` uses another port. Stop the server with Ctrl-C.

Pick a dataset and press Run. CLIP, DINOv2, MAE, and SD-VAE appear one after another. The pictures are the stored readout for that dataset's first seed-42 test image: the input and the retrieval neighbors come from the manifest image files, and each reconstruction or predicted mask is the top-left tile of that cell's qualitative sheet. The scores are the test-set rows in the result CSVs. Run reveals those stored files. On Grace, `sbatch scripts/static_demo.slurm` is the same build and also checks the project inode quota. Machines without `lfs` skip that check.

Rebuilding the pictures needs these inputs, for `clip`, `dinov2`, `mae`, and `sdvae`. The served page does not:

- `data/manifests/<dataset>.csv` and the image files named in those rows
- `results/reconstruction/<encoder>__<dataset>.csv` and `results/retrieval/<encoder>__<dataset>.csv` for all eight datasets
- `results/segmentation/<encoder>__<dataset>.csv` for `pets`, `voc`, `celebamask`, and `kvasir`
- `results/qualitative/reconstruction/<encoder>__<dataset>/sheet.png` and `ids.txt` for all eight datasets
- `results/qualitative/segmentation/<encoder>__<dataset>/sheet.png` and `ids.txt` for the four segmentation datasets

If the PNGs are already in `results/demo/`, rewrite the HTML from the CSVs and manifests, then serve it:

```bash
bash scripts/serve_demo.sh --html-only
```

The Gradio app is the live alternative. It needs an A100 and loads the trained heads for Pets, VOC, CelebAMask, or Kvasir:

```bash
sbatch --time=01:00:00 scripts/demo_gradio.slurm --check
sbatch --time=04:00:00 scripts/demo_gradio.slurm
```

`--check` compares the first Pets neighbors with `results/retrieval/<encoder>__pets.csv` and does not leave the server up. The serve job listens on port 18760 of the GPU node. Its startup request to localhost can fail with HTTP 503 when `WebProxy/0000` is loaded. Use the static page above when that happens.

## Report

The class report is [assets/report.pdf](assets/report.pdf). Compile from `assets/` with TeX Live `pdflatex` and `bibtex` on `report.tex`. The body tables are rounded from the CSVs. Appendix A prints the backing images. Full-precision strings stay in [RESULTS.md](RESULTS.md).