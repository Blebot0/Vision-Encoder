# Results

Last updated: **2026-10-26**. No CSVs yet. Every planned cell is `—`.

**Legend**
- **Bold** = best valid value of that metric within a dataset column
- `—` = planned, not run
- `n/a` = not in the eval plan
- Lower is better: L1, LPIPS, VRAM
- Higher is better: 5-NN, Recall@5, linear probe, mIoU, Dice, FPS

**Setup**
- Encoders: CLIP `openai/clip-vit-base-patch16`, DINOv2 `facebook/dinov2-base`, MAE `facebook/vit-mae-base`, SD-VAE encoder `stabilityai/sd-vae-ft-mse`
- Split: 500 images, 400/100, seed 42, same images for every encoder
- Cell order: reconstruction `L1 / LPIPS`; retrieval `5-NN / Recall@5 / linear probe`; segmentation `mIoU / Dice`
- A blurry CLIP or DINOv2 reconstruction is expected and still gets recorded

## Reconstruction

| Encoder | Imagenette | Food-101 | EuroSAT | QuickDraw | Pets | VOC | CelebAMask | Kvasir |
|---|---|---|---|---|---|---|---|---|
| CLIP | — | — | — | — | — | — | — | — |
| DINOv2 | — | — | — | — | — | — | — | — |
| MAE | — | — | — | — | — | — | — | — |
| SD-VAE | — | — | — | — | — | — | — | — |

Sources: none.

## Retrieval

| Encoder | Imagenette | Food-101 | EuroSAT | QuickDraw | Pets | VOC | CelebAMask | Kvasir |
|---|---|---|---|---|---|---|---|---|
| CLIP | — | — | — | — | — | — | — | — |
| DINOv2 | — | — | — | — | — | — | — | — |
| MAE | — | — | — | — | — | — | — | — |
| SD-VAE | — | — | — | — | — | — | — | — |

Sources: none.

## Segmentation

| Encoder | Pets | VOC | CelebAMask | Kvasir |
|---|---|---|---|---|
| CLIP | — | — | — | — |
| DINOv2 | — | — | — | — |
| MAE | — | — | — | — |
| SD-VAE | — | — | — | — |

Sources: none.

## Efficiency

| Encoder | FPS | Peak VRAM | Run |
|---|---|---|---|
| CLIP | — | — | — |
| DINOv2 | — | — | — |
| MAE | — | — | — |
| SD-VAE | — | — | — |

Sources: none.

## Coverage

`—` is an empty planned cell. `n/a` means that task is not run on that dataset.

| Encoder | Task | Imagenette | Food-101 | EuroSAT | QuickDraw | Pets | VOC | CelebAMask | Kvasir |
|---|---|---|---|---|---|---|---|---|---|
| CLIP | Reconstruction | — | — | — | — | — | — | — | — |
| CLIP | Retrieval | — | — | — | — | — | — | — | — |
| CLIP | Segmentation | n/a | n/a | n/a | n/a | — | — | — | — |
| DINOv2 | Reconstruction | — | — | — | — | — | — | — | — |
| DINOv2 | Retrieval | — | — | — | — | — | — | — | — |
| DINOv2 | Segmentation | n/a | n/a | n/a | n/a | — | — | — | — |
| MAE | Reconstruction | — | — | — | — | — | — | — | — |
| MAE | Retrieval | — | — | — | — | — | — | — | — |
| MAE | Segmentation | n/a | n/a | n/a | n/a | — | — | — | — |
| SD-VAE | Reconstruction | — | — | — | — | — | — | — | — |
| SD-VAE | Retrieval | — | — | — | — | — | — | — | — |
| SD-VAE | Segmentation | n/a | n/a | n/a | n/a | — | — | — | — |
