"""Load manifest rows as 224 RGB tensors and nearest-neighbor masks."""

import os

import numpy as np
import torch
from PIL import Image

from src.data.manifest import ROOT, abs_path, manifest_path, read_manifest
from src.encoders import IMAGE_SIZE, NATIVE_SHAPE

SEG_CLASSES = {
    "pets": 2,
    "voc": 21,
    "celebamask": 19,
    "kvasir": 2,
}


def load_rows(dataset):
    return read_manifest(manifest_path(dataset))


def split_rows(dataset):
    rows = load_rows(dataset)
    train = [row for row in rows if row["split"] == "train"]
    test = [row for row in rows if row["split"] == "test"]
    return train, test


def num_retrieval_classes(dataset):
    labels = [row["label"] for row in load_rows(dataset)]
    return max(labels) + 1


def cache_file(encoder, dataset, image_id):
    parts = image_id.split("/")
    if not image_id or any(part in ("", ".", "..") for part in parts):
        raise ValueError("bad image_id %s" % image_id)
    return os.path.join(ROOT, "data", "cache", encoder, dataset, image_id + ".pt")


def load_rgb(path):
    image = Image.open(abs_path(path)).convert("RGB")
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def load_mask(dataset, path):
    image = Image.open(abs_path(path))
    if dataset == "kvasir":
        image = image.convert("L")
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.NEAREST)
    array = np.asarray(image)
    if array.ndim == 3:
        array = array[:, :, 0]
    if dataset == "kvasir":
        return torch.from_numpy((array > 127).astype(np.int64))
    mask = array.astype(np.int64)
    if dataset == "pets":
        # Official trimap: 1 pet, 2 background, 3 border.
        remapped = np.full(mask.shape, 255, dtype=np.int64)
        remapped[mask == 2] = 0
        remapped[mask == 1] = 1
        mask = remapped
    return torch.from_numpy(mask)


def load_cached_map(path):
    try:
        tensor = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        tensor = torch.load(path, map_location="cpu")
    if tensor.ndim != 3 or tuple(tensor.shape) not in NATIVE_SHAPE.values():
        return tensor.float()
    return tensor.float()


def expected_map_shape(encoder):
    return NATIVE_SHAPE[encoder]
