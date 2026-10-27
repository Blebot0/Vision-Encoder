"""Reconstruction and segmentation losses.

The segmentation objective is cross-entropy plus one minus the mean Dice, so
minimizing it matches the mask. Ignore index 255 is out of both terms.
"""

import lpips
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.metrics import IGNORE_INDEX, l1_distance, mean_dice


class ReconstructionLoss(nn.Module):
    def __init__(self):
        super(ReconstructionLoss, self).__init__()
        self.perceptual = lpips.LPIPS(net="alex")
        for parameter in self.perceptual.parameters():
            parameter.requires_grad = False
        self.eval()

    def train(self, mode=True):
        return super(ReconstructionLoss, self).train(False)

    def forward(self, prediction, target):
        pixel = l1_distance(prediction, target)
        perceptual = self.perceptual(prediction, target).mean()
        return pixel + 0.1 * perceptual, pixel, perceptual


def segmentation_loss(logits, target, num_classes):
    pixel = F.cross_entropy(logits, target, ignore_index=IGNORE_INDEX)
    dice = mean_dice(logits, target, num_classes)
    return pixel + (1.0 - dice), pixel, dice


def _check():
    target = torch.ones(2, 3, 4, 4)
    zeros = torch.zeros_like(target)
    if abs(l1_distance(zeros, target).item() - 1.0) > 1e-6:
        raise SystemExit("zeroed reconstruction L1 is not 1")
    logits = torch.zeros(1, 2, 2, 2)
    mask = torch.tensor([[[0, 1], [1, 255]]])
    logits[0, 0, 0, 0] = 8
    logits[0, 1, 0, 1] = 8
    logits[0, 1, 1, 0] = 8
    dice = mean_dice(logits, mask, 2).item()
    if abs(dice - 1.0) > 1e-5:
        raise SystemExit("perfect mask dice %s" % dice)
    total, _pixel, reported = segmentation_loss(logits, mask, 2)
    if abs(reported.item() - 1.0) > 1e-5 or total.item() > 0.05:
        raise SystemExit("perfect mask loss %s" % total.item())
    print("losses ok")


if __name__ == "__main__":
    _check()
