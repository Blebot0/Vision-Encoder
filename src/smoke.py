"""Cache 32 Imagenette maps and overfit reconstruction plus the linear probe for a few steps.

    python -m src.smoke
"""

import sys

import torch

from src.cache import cache_dataset
from src.data.datasets import load_rows, num_retrieval_classes
from src.evaluate import _check as check_schema
from src.heads import build_head
from src.losses import ReconstructionLoss
from src.losses import _check as check_losses
from src.metrics import _check as check_metrics
from src.train import fit_steps, set_seed


def main():
    print("smoke start")
    check_losses()
    check_metrics()
    check_schema()
    if not torch.cuda.is_available():
        raise SystemExit("smoke test needs a GPU")
    device = "cuda"
    set_seed(42)
    rows = load_rows("imagenette")[:32]
    cache_dataset("clip", "imagenette", limit=32, device=device)
    batch = rows[:4]
    loss_fn = ReconstructionLoss().to(device)
    recon = build_head("reconstruction", "clip").to(device)
    recon_losses, pixel_losses, prediction, _pooled = fit_steps(
        "reconstruction", recon, batch, "clip", "imagenette", steps=20, batch_size=4, device=device, loss_fn=loss_fn
    )
    if tuple(prediction.shape) != (4, 3, 224, 224):
        raise SystemExit("reconstruction shape %s" % (tuple(prediction.shape),))
    total_dropped = recon_losses[-1] < recon_losses[0]
    pixel_dropped = pixel_losses[-1] < pixel_losses[0]
    if not (total_dropped or pixel_dropped):
        raise SystemExit("reconstruction loss did not drop: %s l1 %s" % (recon_losses, pixel_losses))
    del recon, loss_fn, prediction
    torch.cuda.empty_cache()
    probe = build_head("retrieval", "clip", num_classes=num_retrieval_classes("imagenette")).to(device)
    probe_losses, _pixel, _prediction, pooled = fit_steps(
        "retrieval", probe, batch, "clip", "imagenette", steps=20, batch_size=4, device=device
    )
    if tuple(pooled.shape) != (4, 256):
        raise SystemExit("retrieval shape %s" % (tuple(pooled.shape),))
    if not probe_losses[-1] < probe_losses[0]:
        raise SystemExit("probe loss did not drop: %s" % probe_losses)
    print("reconstruction losses %s" % recon_losses)
    print("reconstruction l1 %s" % pixel_losses)
    print("probe losses %s" % probe_losses)
    print("smoke ok")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
