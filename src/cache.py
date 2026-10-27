"""Float32 cache of pre-adapter encoder maps.

    python -m src.cache --encoder clip --dataset imagenette
    python -m src.cache --encoder clip --dataset imagenette --limit 32
"""

import argparse
import os
import subprocess
import sys

import torch

from src.data.datasets import cache_file, expected_map_shape, load_cached_map, load_rgb, load_rows
from src.data.manifest import ROOT
from src.encoders import build_encoder

BATCH = 32
PROJECT_QUOTA = "229925"


def _usable(path, shape):
    if not os.path.isfile(path):
        return False
    try:
        tensor = load_cached_map(path)
    except (OSError, RuntimeError, ValueError):
        return False
    return tuple(getattr(tensor, "shape", None)) == tuple(shape)


def inode_headroom():
    output = subprocess.check_output(
        ["lfs", "quota", "-p", PROJECT_QUOTA, "/scratch"], universal_newlines=True
    )
    for line in output.splitlines():
        parts = line.split()
        if len(parts) >= 8 and parts[0] == "/scratch":
            return int(parts[7]) - int(parts[5])
    raise RuntimeError("could not read project inode quota")


def cache_dataset(encoder_name, dataset, limit=None, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = load_rows(dataset)
    if limit is not None:
        rows = rows[:limit]
    shape = expected_map_shape(encoder_name)
    pending = []
    for row in rows:
        path = cache_file(encoder_name, dataset, row["image_id"])
        if _usable(path, shape):
            continue
        pending.append((row, path))
    print("%s %s cached %d pending %d" % (encoder_name, dataset, len(rows) - len(pending), len(pending)))
    if not pending:
        return len(rows)
    headroom = inode_headroom()
    # Class subdirectories for Food-101 and QuickDraw cost extra inodes.
    needed = len(pending) + 150
    if headroom < needed:
        raise SystemExit(
            "inode headroom %d is below %d; not caching %s %s" % (headroom, needed, encoder_name, dataset)
        )
    print("inode headroom %d" % headroom)
    encoder = build_encoder(encoder_name).to(device)
    written = 0
    for start in range(0, len(pending), BATCH):
        chunk = pending[start:start + BATCH]
        images = torch.stack([load_rgb(row["path"]) for row, _path in chunk], dim=0).to(device)
        features = encoder(images).detach().cpu().float()
        if tuple(features.shape[1:]) != tuple(shape):
            raise RuntimeError("%s map %s != %s" % (encoder_name, tuple(features.shape[1:]), shape))
        for feature, (_row, path) in zip(features, chunk):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            # clone() drops the rest of the batch storage. A plain slice is
            # contiguous, and torch.save would otherwise write the whole batch.
            torch.save(feature.detach().clone(), path)
            written += 1
        print("wrote %d/%d" % (written, len(pending)))
    del encoder
    if device == "cuda":
        torch.cuda.empty_cache()
    return len(rows)


def _load_saved(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def repack_cache():
    """Rewrite maps that accidentally stored a whole batch in one file."""
    root = os.path.join(ROOT, "data", "cache")
    paths = []
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            if name.endswith(".pt"):
                paths.append(os.path.join(dirpath, name))
    paths.sort()
    print("repack candidates %d" % len(paths))
    rewritten = 0
    for index, path in enumerate(paths, start=1):
        tensor = _load_saved(path)
        logical = tensor.numel() * tensor.element_size()
        if tensor.untyped_storage().size() == logical:
            continue
        cloned = tensor.detach().clone()
        if tuple(cloned.shape) != tuple(tensor.shape) or cloned.untyped_storage().size() != logical:
            raise RuntimeError("repack failed for %s" % path)
        temporary = path + ".repack"
        torch.save(cloned, temporary)
        os.replace(temporary, path)
        rewritten += 1
        if index == 1 or index % 500 == 0 or index == len(paths):
            print("checked %d/%d rewritten %d" % (index, len(paths), rewritten))
    print("repack done rewritten %d" % rewritten)
    return rewritten


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder")
    parser.add_argument("--dataset")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--repack", action="store_true")
    args = parser.parse_args(argv[1:])
    if args.repack:
        repack_cache()
        return 0
    if not args.encoder or not args.dataset:
        parser.error("--encoder and --dataset are required unless --repack is set")
    cache_dataset(args.encoder, args.dataset, limit=args.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv) or 0)
