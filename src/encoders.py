"""Frozen encoder wrappers. Native maps only; the adapter lives in heads.py.

Input is a float tensor (B, 3, 224, 224) in [0, 1], already resized. Each wrapper
applies its own normalization and returns a float32 map:

    clip    (B, 768, 14, 14)
    dinov2  (B, 768, 16, 16)
    mae     (B, 768, 14, 14)
    sdvae   (B, 4, 28, 28)

    python -m src.encoders
    python -m src.encoders clip dinov2
"""

import sys

import torch
import torch.nn as nn

ENCODER_NAMES = ("clip", "dinov2", "mae", "sdvae")

CHECKPOINT_IDS = {
    "clip": "openai/clip-vit-base-patch16",
    "dinov2": "facebook/dinov2-base",
    "mae": "facebook/vit-mae-base",
    "sdvae": "stabilityai/sd-vae-ft-mse",
}

NATIVE_SHAPE = {
    "clip": (768, 14, 14),
    "dinov2": (768, 16, 16),
    "mae": (768, 14, 14),
    "sdvae": (4, 28, 28),
}

# CLIP's published image mean and std. DINOv2 and MAE use ImageNet.
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

IMAGE_SIZE = 224


def build_encoder(name):
    if name not in CHECKPOINT_IDS:
        raise ValueError("unknown encoder %s" % name)
    if name == "clip":
        return ClipEncoder()
    if name == "dinov2":
        return DinoEncoder()
    if name == "mae":
        return MaeEncoder()
    return SdVaeEncoder()


class FrozenEncoder(nn.Module):
    def __init__(self, name):
        super(FrozenEncoder, self).__init__()
        self.encoder_name = name
        self.checkpoint_id = CHECKPOINT_IDS[name]

    def freeze(self):
        self.eval()
        for parameter in self.parameters():
            parameter.requires_grad = False

    def train(self, mode=True):
        return super(FrozenEncoder, self).train(False)

    def _check_images(self, images):
        expected = (3, IMAGE_SIZE, IMAGE_SIZE)
        if images.ndim != 4 or tuple(images.shape[1:]) != expected:
            raise ValueError("expected (B, 3, 224, 224), got %s" % (tuple(images.shape),))
        return images.float()

    def forward(self, images):
        images = self._check_images(images)
        with torch.no_grad():
            return self.encode(images)


class NormalizedEncoder(FrozenEncoder):
    def __init__(self, name, mean, std):
        super(NormalizedEncoder, self).__init__(name)
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

    def normalize(self, images):
        return (images - self.mean) / self.std


def tokens_to_map(tokens):
    """(B, H*W, C) patch tokens, CLS already removed, to (B, C, H, W)."""
    batch, count, channels = tokens.shape
    side = int(round(count ** 0.5))
    if side * side != count:
        raise RuntimeError("patch count %d is not a square grid" % count)
    return tokens.transpose(1, 2).reshape(batch, channels, side, side).contiguous()


class ClipEncoder(NormalizedEncoder):
    def __init__(self):
        super(ClipEncoder, self).__init__("clip", CLIP_MEAN, CLIP_STD)
        from transformers import CLIPVisionModel

        self.backbone = CLIPVisionModel.from_pretrained(self.checkpoint_id)
        self.freeze()

    def encode(self, images):
        hidden = self.backbone(pixel_values=self.normalize(images)).last_hidden_state
        return tokens_to_map(hidden[:, 1:, :])


class DinoEncoder(NormalizedEncoder):
    def __init__(self):
        super(DinoEncoder, self).__init__("dinov2", IMAGENET_MEAN, IMAGENET_STD)
        from transformers import Dinov2Model

        self.backbone = Dinov2Model.from_pretrained(self.checkpoint_id)
        self.freeze()

    def encode(self, images):
        hidden = self.backbone(pixel_values=self.normalize(images)).last_hidden_state
        return tokens_to_map(hidden[:, 1:, :])


class MaeEncoder(NormalizedEncoder):
    def __init__(self):
        super(MaeEncoder, self).__init__("mae", IMAGENET_MEAN, IMAGENET_STD)
        from transformers import ViTMAEModel

        self.backbone = ViTMAEModel.from_pretrained(self.checkpoint_id)
        # The checkpoint masks 75% of patches. An empty mask keeps every patch,
        # and an identity noise vector keeps those patches in raster order.
        self.backbone.config.mask_ratio = 0.0
        self.freeze()

    def encode(self, images):
        normalized = self.normalize(images)
        patch = self.backbone.config.patch_size
        if not isinstance(patch, int):
            patch = patch[0]
        patches = (IMAGE_SIZE // patch) ** 2
        noise = torch.arange(patches, device=normalized.device, dtype=normalized.dtype)
        noise = noise.unsqueeze(0).expand(normalized.shape[0], -1)
        output = self.backbone(pixel_values=normalized, noise=noise)
        if output.mask is not None and not torch.equal(output.mask, torch.zeros_like(output.mask)):
            raise RuntimeError("MAE forward applied a non-empty mask")
        return tokens_to_map(output.last_hidden_state[:, 1:, :])


class SdVaeEncoder(FrozenEncoder):
    def __init__(self):
        super(SdVaeEncoder, self).__init__("sdvae")
        from diffusers import AutoencoderKL

        self.backbone = AutoencoderKL.from_pretrained(self.checkpoint_id)
        self.freeze()

    def encode(self, images):
        # Posterior mean only. Do not sample, and do not apply the diffusion
        # scaling factor 0.18215.
        latent = images * 2.0 - 1.0
        posterior = self.backbone.encode(latent).latent_dist
        return posterior.mean.float().contiguous()


def shape_check(names, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    images = torch.rand(2, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    for name in names:
        encoder = build_encoder(name).to(device)
        output = encoder(images)
        expected = (images.shape[0],) + NATIVE_SHAPE[name]
        if tuple(output.shape) != expected:
            raise SystemExit("%s shape %s != %s" % (name, tuple(output.shape), expected))
        if output.dtype != torch.float32:
            raise SystemExit("%s dtype %s" % (name, output.dtype))
        if any(parameter.requires_grad for parameter in encoder.parameters()):
            raise SystemExit("%s has a trainable parameter" % name)
        encoder.train()
        if encoder.training or encoder.backbone.training:
            raise SystemExit("%s left eval mode" % name)
        if name == "mae" and not torch.equal(output, encoder(images)):
            raise SystemExit("MAE forward is not deterministic")
        print("%s %s ok" % (name, tuple(output.shape)))
        del encoder
        if device == "cuda":
            torch.cuda.empty_cache()
    print("shape check ok")


def main(argv):
    names = argv[1:] or list(ENCODER_NAMES)
    unknown = [name for name in names if name not in CHECKPOINT_IDS]
    if unknown:
        raise SystemExit("unknown encoder %s" % unknown)
    shape_check(names)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv) or 0)
