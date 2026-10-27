"""Train one head for one encoder and one dataset.

    python -m src.train --task reconstruction --encoder clip --dataset imagenette
"""

import argparse
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F

from src.data.datasets import (
    SEG_CLASSES,
    cache_file,
    load_cached_map,
    load_mask,
    load_rgb,
    num_retrieval_classes,
    split_rows,
)
from src.data.manifest import ROOT, SEED
from src.encoders import CHECKPOINT_IDS
from src.evaluate import write_result
from src.heads import build_head
from src.losses import ReconstructionLoss, segmentation_loss
from src.metrics import confusion, five_nn, scores_from_confusion


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def batches(rows, order, batch_size):
    for start in range(0, len(order), batch_size):
        yield [rows[index] for index in order[start:start + batch_size]]


def load_native(encoder, dataset, rows, device):
    maps = []
    for row in rows:
        path = cache_file(encoder, dataset, row["image_id"])
        if not os.path.isfile(path):
            raise SystemExit("missing cache %s" % path)
        maps.append(load_cached_map(path))
    return torch.stack(maps, dim=0).to(device)


def reconstruction_step(head, loss_fn, native, images):
    prediction = head(native)
    target = images * 2.0 - 1.0
    total, pixel, perceptual = loss_fn(prediction, target)
    return total, prediction, pixel, perceptual


def retrieval_step(head, native, labels):
    pooled, normalized, logits = head(native)
    loss = F.cross_entropy(logits, labels)
    return loss, pooled, normalized, logits


def segmentation_step(head, native, masks, num_classes):
    logits = head(native)
    total, _pixel, _dice = segmentation_loss(logits, masks, num_classes)
    return total, logits


def fit_steps(task, head, rows, encoder, dataset, steps, batch_size, device, loss_fn=None):
    """A few optimizer steps on a repeated batch. Returns total losses and L1 losses."""
    if task == "segmentation":
        num_classes = SEG_CLASSES[dataset]
    else:
        num_classes = None
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    losses = []
    pixel_losses = []
    last_prediction = None
    last_pooled = None
    cursor = 0
    head.train()
    while len(losses) < steps:
        batch = rows[cursor:cursor + batch_size]
        if len(batch) < batch_size:
            cursor = 0
            batch = rows[:batch_size]
        else:
            cursor += batch_size
        native = load_native(encoder, dataset, batch, device)
        optimizer.zero_grad(set_to_none=True)
        if task == "reconstruction":
            images = torch.stack([load_rgb(row["path"]) for row in batch], dim=0).to(device)
            loss, prediction, pixel, _perceptual = reconstruction_step(head, loss_fn, native, images)
            last_prediction = prediction
            pixel_losses.append(float(pixel.detach()))
        elif task == "retrieval":
            labels = torch.tensor([row["label"] for row in batch], device=device)
            loss, pooled, _normalized, _logits = retrieval_step(head, native, labels)
            last_pooled = pooled
        else:
            masks = torch.stack([load_mask(dataset, row["mask_path"]) for row in batch], dim=0).to(device)
            loss, _logits = segmentation_step(head, native, masks, num_classes)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return losses, pixel_losses, last_prediction, last_pooled


def _collect(task, head, rows, encoder, dataset, device, batch_size, loss_fn, num_classes):
    head.eval()
    pixel_sum = 0.0
    perceptual_sum = 0.0
    count = 0
    vectors = []
    labels = []
    logit_correct = 0
    logit_count = 0
    matrix = None
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            native = load_native(encoder, dataset, batch, device)
            if task == "reconstruction":
                images = torch.stack([load_rgb(row["path"]) for row in batch], dim=0).to(device)
                _total, _prediction, pixel, perceptual = reconstruction_step(head, loss_fn, native, images)
                pixel_sum += float(pixel) * len(batch)
                perceptual_sum += float(perceptual) * len(batch)
                count += len(batch)
            elif task == "retrieval":
                label = torch.tensor([row["label"] for row in batch], device=device)
                _loss, _pooled, normalized, logits = retrieval_step(head, native, label)
                vectors.append(normalized.cpu())
                labels.append(label.cpu())
                logit_correct += int((logits.argmax(dim=1) == label).sum())
                logit_count += len(batch)
            else:
                masks = torch.stack([load_mask(dataset, row["mask_path"]) for row in batch], dim=0).to(device)
                logits = head(native)
                seen = confusion(logits.argmax(dim=1), masks, num_classes)
                matrix = seen if matrix is None else matrix + seen
    if task == "reconstruction":
        return {"l1": pixel_sum / count, "lpips": perceptual_sum / count}
    if task == "retrieval":
        return torch.cat(vectors, dim=0), torch.cat(labels, dim=0), logit_correct / float(logit_count)
    return matrix


def train_one(task, encoder, dataset, epochs=40, batch_size=32, device=None, seed=SEED):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(seed)
    train_rows, test_rows = split_rows(dataset)
    if task == "segmentation":
        num_classes = SEG_CLASSES[dataset]
    elif task == "retrieval":
        num_classes = num_retrieval_classes(dataset)
    else:
        num_classes = None
    head = build_head(task, encoder, num_classes).to(device)
    loss_fn = ReconstructionLoss().to(device) if task == "reconstruction" else None
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    generator = torch.Generator()
    generator.manual_seed(seed)
    for epoch in range(epochs):
        order = torch.randperm(len(train_rows), generator=generator).tolist()
        total = 0.0
        seen = 0
        head.train()
        for batch in batches(train_rows, order, batch_size):
            native = load_native(encoder, dataset, batch, device)
            optimizer.zero_grad(set_to_none=True)
            if task == "reconstruction":
                images = torch.stack([load_rgb(row["path"]) for row in batch], dim=0).to(device)
                loss, _prediction, _pixel, _perceptual = reconstruction_step(head, loss_fn, native, images)
            elif task == "retrieval":
                labels = torch.tensor([row["label"] for row in batch], device=device)
                loss, _pooled, _normalized, _logits = retrieval_step(head, native, labels)
            else:
                masks = torch.stack([load_mask(dataset, row["mask_path"]) for row in batch], dim=0).to(device)
                loss, _logits = segmentation_step(head, native, masks, num_classes)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(batch)
            seen += len(batch)
        print("epoch %d loss %.6f" % (epoch + 1, total / seen))
    checkpoint_dir = os.path.join(ROOT, "checkpoints", task)
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint = os.path.join(checkpoint_dir, "%s__%s.pt" % (encoder, dataset))
    torch.save({"task": task, "encoder": encoder, "dataset": dataset, "seed": seed, "state_dict": head.state_dict()}, checkpoint)
    if task == "reconstruction":
        metrics = _collect(task, head, test_rows, encoder, dataset, device, batch_size, loss_fn, num_classes)
    elif task == "retrieval":
        train_vectors, train_labels, _train_acc = _collect(
            task, head, train_rows, encoder, dataset, device, batch_size, loss_fn, num_classes
        )
        test_vectors, test_labels, probe_acc = _collect(
            task, head, test_rows, encoder, dataset, device, batch_size, loss_fn, num_classes
        )
        knn_acc, recall = five_nn(train_vectors, train_labels, test_vectors, test_labels)
        metrics = {
            "knn_acc": knn_acc,
            "recall_at_5": recall,
            "linear_probe_acc": probe_acc,
            "label_note": "",
        }
    else:
        matrix = _collect(task, head, test_rows, encoder, dataset, device, batch_size, loss_fn, num_classes)
        miou, dice = scores_from_confusion(matrix.float())
        metrics = {"miou": float(miou), "dice": float(dice)}
    path = write_result(
        task, encoder, CHECKPOINT_IDS[encoder], dataset, len(train_rows), len(test_rows), metrics, seed
    )
    print("wrote %s" % path)
    return path


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=("reconstruction", "retrieval", "segmentation"))
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args(argv[1:])
    train_one(args.task, args.encoder, args.dataset, epochs=args.epochs, batch_size=args.batch_size)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv) or 0)
