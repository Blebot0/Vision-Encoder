"""Per-task adapter and heads. Trunk weights are separate for each task."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.encoders import NATIVE_SHAPE

GRID = 16


class Adapter(nn.Module):
    def __init__(self, channels):
        super(Adapter, self).__init__()
        self.proj = nn.Conv2d(channels, 256, kernel_size=1)

    def forward(self, native):
        projected = self.proj(native)
        return F.interpolate(projected, size=(GRID, GRID), mode="bilinear", align_corners=False)


class UpsampleTrunk(nn.Module):
    """256x16x16 to 16x224x224. No skip connections."""

    def __init__(self):
        super(UpsampleTrunk, self).__init__()
        self.stem = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.up = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
        )

    def forward(self, adapted):
        hidden = self.up(self.stem(adapted))
        return F.interpolate(hidden, size=(224, 224), mode="bilinear", align_corners=False)


class ReconstructionHead(nn.Module):
    def __init__(self, channels):
        super(ReconstructionHead, self).__init__()
        self.adapter = Adapter(channels)
        self.trunk = UpsampleTrunk()
        self.to_rgb = nn.Conv2d(16, 3, kernel_size=3, padding=1)

    def forward(self, native):
        features = self.trunk(self.adapter(native))
        return torch.tanh(self.to_rgb(features))


class SegmentationHead(nn.Module):
    def __init__(self, channels, num_classes):
        super(SegmentationHead, self).__init__()
        self.adapter = Adapter(channels)
        self.trunk = UpsampleTrunk()
        self.classifier = nn.Conv2d(16, num_classes, kernel_size=1)

    def forward(self, native):
        features = self.trunk(self.adapter(native))
        return self.classifier(features)


class RetrievalHead(nn.Module):
    def __init__(self, channels, num_classes):
        super(RetrievalHead, self).__init__()
        self.adapter = Adapter(channels)
        self.probe = nn.Linear(256, num_classes)

    def forward(self, native):
        adapted = self.adapter(native)
        pooled = adapted.mean(dim=(2, 3))
        normalized = F.normalize(pooled, dim=1)
        logits = self.probe(pooled)
        return pooled, normalized, logits


def build_head(task, encoder_name, num_classes=None):
    channels = NATIVE_SHAPE[encoder_name][0]
    if task == "reconstruction":
        return ReconstructionHead(channels)
    if task == "segmentation":
        return SegmentationHead(channels, num_classes)
    if task == "retrieval":
        return RetrievalHead(channels, num_classes)
    raise ValueError("unknown task %s" % task)
