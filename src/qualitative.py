"""Save qualitative test predictions and retrieval neighbor ids.

One PNG per test image does not fit the project inode cap, so each
reconstruction and segmentation cell writes one sheet of the full test
set plus the image ids in the same order:

    results/qualitative/<task>/<encoder>__<dataset>/sheet.png
    results/qualitative/<task>/<encoder>__<dataset>/ids.txt

Retrieval keeps the existing metric row and appends the five train
neighbor ids for every test image.

    python -m src.qualitative
    python -m src.qualitative --encoder clip
"""

import argparse
import csv
import os
import sys

import numpy as np
import torch
from PIL import Image

from src.cache import inode_headroom
from src.data.datasets import SEG_CLASSES, num_retrieval_classes, split_rows
from src.data.manifest import ROOT
from src.encoders import CHECKPOINT_IDS, ENCODER_NAMES
from src.evaluate import result_path, write_retrieval_neighbors
from src.heads import build_head
from src.metrics import five_nn
from src.train import _collect, load_native

DATASETS = [
    "imagenette",
    "food101",
    "eurosat",
    "quickdraw",
    "pets",
    "voc",
    "celebamask",
    "kvasir",
]
SEG_DATASETS = ["pets", "voc", "celebamask", "kvasir"]
TILE = 224
COLUMNS = 10
# Two files per image cell, plus the cell directory. Leave room for other jobs.
INODE_MARGIN = 400


def _palette():
    colors = np.zeros((256, 3), dtype=np.uint8)
    for class_id in range(256):
        red = green = blue = 0
        value = class_id
        for bit in range(8):
            red |= ((value >> 0) & 1) << (7 - bit)
            green |= ((value >> 1) & 1) << (7 - bit)
            blue |= ((value >> 2) & 1) << (7 - bit)
            value >>= 3
        colors[class_id] = (red, green, blue)
    return colors


PALETTE = _palette()


def _load_head(task, encoder, dataset, device):
    if task == "segmentation":
        num_classes = SEG_CLASSES[dataset]
    elif task == "retrieval":
        num_classes = num_retrieval_classes(dataset)
    else:
        num_classes = None
    head = build_head(task, encoder, num_classes)
    path = os.path.join(ROOT, "checkpoints", task, "%s__%s.pt" % (encoder, dataset))
    try:
        blob = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location="cpu")
    head.load_state_dict(blob["state_dict"])
    return head.to(device).eval()


def _sheet(tiles):
    rows = (len(tiles) + COLUMNS - 1) // COLUMNS
    sheet = Image.new("RGB", (COLUMNS * TILE, rows * TILE))
    for index, tile in enumerate(tiles):
        image = Image.fromarray(tile, mode="RGB")
        sheet.paste(image, ((index % COLUMNS) * TILE, (index // COLUMNS) * TILE))
    return sheet


def _write_sheet(task, encoder, dataset, tiles, image_ids):
    directory = os.path.join(ROOT, "results", "qualitative", task, "%s__%s" % (encoder, dataset))
    os.makedirs(directory, exist_ok=True)
    _sheet(tiles).save(os.path.join(directory, "sheet.png"), format="PNG")
    with open(os.path.join(directory, "ids.txt"), "w") as handle:
        for image_id in image_ids:
            handle.write(image_id + "\n")
    print("wrote %s (%d)" % (directory, len(image_ids)))


def _reconstruction_tiles(head, rows, encoder, dataset, device):
    tiles = []
    with torch.no_grad():
        for start in range(0, len(rows), 32):
            batch = rows[start:start + 32]
            native = load_native(encoder, dataset, batch, device)
            prediction = head(native).clamp(-1.0, 1.0)
            image = ((prediction + 1.0) * 127.5).round().to(torch.uint8).cpu().numpy()
            tiles.extend(np.transpose(frame, (1, 2, 0)) for frame in image)
    return tiles


def _segmentation_tiles(head, rows, encoder, dataset, device):
    tiles = []
    with torch.no_grad():
        for start in range(0, len(rows), 32):
            batch = rows[start:start + 32]
            native = load_native(encoder, dataset, batch, device)
            labels = head(native).argmax(dim=1).cpu().numpy()
            tiles.extend(PALETTE[frame] for frame in labels)
    return tiles


def _check_metrics(encoder, dataset, knn_acc, recall, probe_acc):
    path = result_path("retrieval", encoder, dataset)
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    summary = next(row for row in rows if row.get("knn_acc"))
    pairs = (
        ("knn_acc", knn_acc),
        ("recall_at_5", recall),
        ("linear_probe_acc", probe_acc),
    )
    for name, value in pairs:
        if abs(float(summary[name]) - float(value)) > 1e-5:
            raise SystemExit(
                "%s %s %s csv %s recomputed %s" % (encoder, dataset, name, summary[name], value)
            )
    return summary


def dump_images(task, encoder, dataset, device):
    _train_rows, test_rows = split_rows(dataset)
    head = _load_head(task, encoder, dataset, device)
    if task == "reconstruction":
        tiles = _reconstruction_tiles(head, test_rows, encoder, dataset, device)
    else:
        tiles = _segmentation_tiles(head, test_rows, encoder, dataset, device)
    if len(tiles) != len(test_rows):
        raise SystemExit("tile count %d != test %d" % (len(tiles), len(test_rows)))
    _write_sheet(task, encoder, dataset, tiles, [row["image_id"] for row in test_rows])


def dump_retrieval(encoder, dataset, device):
    train_rows, test_rows = split_rows(dataset)
    head = _load_head("retrieval", encoder, dataset, device)
    train_vectors, _train_labels, _train_acc = _collect(
        "retrieval", head, train_rows, encoder, dataset, device, 32, None, None
    )
    test_vectors, test_labels, probe_acc = _collect(
        "retrieval", head, test_rows, encoder, dataset, device, 32, None, None
    )
    knn_acc, recall = five_nn(train_vectors, _train_labels, test_vectors, test_labels)
    _check_metrics(encoder, dataset, knn_acc, recall, probe_acc)
    _scores, index = (test_vectors @ train_vectors.t()).topk(5, dim=1, largest=True)
    queries = []
    for row_index, row in enumerate(test_rows):
        neighbors = [train_rows[int(item)]["image_id"] for item in index[row_index].tolist()]
        queries.append({"query_image_id": row["image_id"], "neighbors": neighbors})
    path = write_retrieval_neighbors(encoder, dataset, queries)
    print("wrote %s (%d queries)" % (path, len(queries)))


def _cells(encoder):
    cells = []
    for dataset in DATASETS:
        cells.append(("reconstruction", encoder, dataset))
        cells.append(("retrieval", encoder, dataset))
    for dataset in SEG_DATASETS:
        cells.append(("segmentation", encoder, dataset))
    return cells


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", choices=tuple(CHECKPOINT_IDS))
    args = parser.parse_args(argv[1:])
    encoders = [args.encoder] if args.encoder else list(ENCODER_NAMES)
    cells = [cell for encoder in encoders for cell in _cells(encoder)]
    image_cells = sum(1 for task, _encoder, _dataset in cells if task != "retrieval")
    needed = image_cells * 3 + INODE_MARGIN
    headroom = inode_headroom()
    print("inode headroom %d needed %d" % (headroom, needed))
    if headroom < needed:
        raise SystemExit("inode headroom %d is below %d" % (headroom, needed))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for task, encoder, dataset in cells:
        if task == "retrieval":
            dump_retrieval(encoder, dataset, device)
        else:
            dump_images(task, encoder, dataset, device)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv) or 0)
