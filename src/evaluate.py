"""Write one result CSV per run. This is the only results writer.

Efficiency timing is also started from here:

    python -m src.evaluate --task efficiency --encoder clip
"""

import argparse
import csv
import gc
import os
import shutil
import sys
import time

import torch

from src.data.manifest import ROOT, SEED

COMMON_COLUMNS = [
    "encoder",
    "checkpoint_id",
    "dataset",
    "task",
    "n_train",
    "n_test",
    "seed",
]

TASK_COLUMNS = {
    "reconstruction": ["l1", "lpips"],
    "retrieval": ["knn_acc", "recall_at_5", "linear_probe_acc", "label_note"],
    "segmentation": ["miou", "dice"],
}

EFFICIENCY_COLUMNS = ["encoder", "stage", "fps", "peak_vram_mb", "batch_size"]


def result_path(task, encoder, dataset):
    return os.path.join(ROOT, "results", task, "%s__%s.csv" % (encoder, dataset))


def efficiency_path(encoder):
    return os.path.join(ROOT, "results", "efficiency", "%s.csv" % encoder)


def _write_csv(path, columns, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def write_result(task, encoder, checkpoint_id, dataset, n_train, n_test, metrics, seed=SEED, output_root=None):
    if task not in TASK_COLUMNS:
        raise ValueError("unknown task %s" % task)
    row = {
        "encoder": encoder,
        "checkpoint_id": checkpoint_id,
        "dataset": dataset,
        "task": task,
        "n_train": n_train,
        "n_test": n_test,
        "seed": seed,
    }
    row.update(metrics)
    if task == "retrieval" and dataset == "kvasir":
        row["label_note"] = "constant_class"
    if output_root is None:
        path = result_path(task, encoder, dataset)
    else:
        path = os.path.join(output_root, task, "%s__%s.csv" % (encoder, dataset))
    _write_csv(path, COMMON_COLUMNS + TASK_COLUMNS[task], [row])
    return path


NEIGHBOR_COLUMNS = [
    "query_image_id",
    "neighbor_1",
    "neighbor_2",
    "neighbor_3",
    "neighbor_4",
    "neighbor_5",
]


def write_retrieval_neighbors(encoder, dataset, queries):
    """Keep the metric row and append one row of five neighbor ids per test image."""
    path = result_path("retrieval", encoder, dataset)
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames)
        existing = list(reader)
    summary = None
    for row in existing:
        if row.get("knn_acc"):
            summary = row
            break
    if summary is None:
        raise SystemExit("retrieval CSV has no metric row: %s" % path)
    columns = [name for name in fieldnames if name not in NEIGHBOR_COLUMNS] + NEIGHBOR_COLUMNS
    metric_row = {column: summary.get(column, "") for column in columns}
    for column in NEIGHBOR_COLUMNS:
        metric_row[column] = ""
    rows = [metric_row]
    for query in queries:
        item = {column: "" for column in columns}
        item["encoder"] = summary.get("encoder", encoder)
        item["checkpoint_id"] = summary.get("checkpoint_id", "")
        item["dataset"] = summary.get("dataset", dataset)
        item["task"] = "retrieval"
        item["query_image_id"] = query["query_image_id"]
        neighbors = query["neighbors"]
        if len(neighbors) != 5:
            raise SystemExit("expected 5 neighbors, got %d" % len(neighbors))
        for index, neighbor in enumerate(neighbors):
            item["neighbor_%d" % (index + 1)] = neighbor
        rows.append(item)
    _write_csv(path, columns, rows)
    return path


def write_efficiency(encoder, rows, output_root=None):
    payload = []
    for row in rows:
        item = {"encoder": encoder}
        item.update(row)
        payload.append(item)
    if output_root is None:
        path = efficiency_path(encoder)
    else:
        path = os.path.join(output_root, "efficiency", "%s.csv" % encoder)
    _write_csv(path, EFFICIENCY_COLUMNS, payload)
    return path


WARMUP_STEPS = 50
TIMED_STEPS = 50
EFFICIENCY_BATCH = 1
# One trained head per task. Throughput depends on the architecture, and these
# checkpoints exist for every encoder.
HEAD_DATASETS = {
    "reconstruction": "imagenette",
    "retrieval": "imagenette",
    "segmentation": "pets",
}


def _load_checkpoint(task, encoder, dataset):
    path = os.path.join(ROOT, "checkpoints", task, "%s__%s.pt" % (encoder, dataset))
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _build_timed_modules(encoder_name, task=None):
    from src.data.datasets import SEG_CLASSES, num_retrieval_classes
    from src.encoders import build_encoder
    from src.heads import build_head

    encoder = build_encoder(encoder_name).to("cuda")
    if task is None:
        return encoder, None
    dataset = HEAD_DATASETS[task]
    if task == "reconstruction":
        head = build_head(task, encoder_name)
    elif task == "retrieval":
        head = build_head(task, encoder_name, num_retrieval_classes(dataset))
    else:
        head = build_head(task, encoder_name, SEG_CLASSES[dataset])
    head.load_state_dict(_load_checkpoint(task, encoder_name, dataset)["state_dict"])
    return encoder, head.to("cuda").eval()


def _time_forward(forward):
    with torch.inference_mode():
        for _ in range(WARMUP_STEPS):
            forward()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        for _ in range(TIMED_STEPS):
            forward()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
    fps = TIMED_STEPS / elapsed
    peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    return fps, peak_mb


def measure_efficiency(encoder_name):
    """Time the frozen encoder alone, then the encoder plus each trained head."""
    if not torch.cuda.is_available():
        raise SystemExit("efficiency timing needs a GPU")
    image = torch.rand(EFFICIENCY_BATCH, 3, 224, 224, device="cuda")
    rows = []
    stages = [None, "reconstruction", "retrieval", "segmentation"]
    for task in stages:
        gc.collect()
        torch.cuda.empty_cache()
        encoder, head = _build_timed_modules(encoder_name, task)

        def forward(encoder=encoder, head=head):
            native = encoder(image)
            if head is not None:
                head(native)

        fps, peak_mb = _time_forward(forward)
        stage = "encoder" if task is None else "encoder+" + task
        rows.append({
            "stage": stage,
            "fps": fps,
            "peak_vram_mb": peak_mb,
            "batch_size": EFFICIENCY_BATCH,
        })
        print("%s %s fps %.4f peak_vram_mb %.4f" % (encoder_name, stage, fps, peak_mb))
        del encoder, head, forward
    path = write_efficiency(encoder_name, rows)
    print("wrote %s" % path)
    return path


def _check():
    base = os.path.join(ROOT, ".tmp", "schema_check")
    recon = write_result(
        "reconstruction", "clip", "openai/clip-vit-base-patch16", "imagenette", 400, 100,
        {"l1": 0.1, "lpips": 0.2}, output_root=base,
    )
    retrieval = write_result(
        "retrieval", "clip", "openai/clip-vit-base-patch16", "kvasir", 400, 100,
        {"knn_acc": 1.0, "recall_at_5": 1.0, "linear_probe_acc": 1.0}, output_root=base,
    )
    efficiency = write_efficiency(
        "clip", [{"stage": "encoder", "fps": 10.0, "peak_vram_mb": 1000.0, "batch_size": 1}], output_root=base,
    )
    try:
        for path, columns in (
            (recon, COMMON_COLUMNS + TASK_COLUMNS["reconstruction"]),
            (retrieval, COMMON_COLUMNS + TASK_COLUMNS["retrieval"]),
            (efficiency, EFFICIENCY_COLUMNS),
        ):
            with open(path, newline="") as handle:
                reader = csv.DictReader(handle)
                if list(reader.fieldnames) != columns:
                    raise SystemExit("columns %s != %s" % (reader.fieldnames, columns))
                row = next(reader)
            if path == retrieval and row["label_note"] != "constant_class":
                raise SystemExit("kvasir label_note")
        if not recon.startswith(base):
            raise SystemExit(recon)
    finally:
        shutil.rmtree(base, ignore_errors=True)
    print("evaluate ok")


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--task", choices=("efficiency",))
    parser.add_argument("--encoder")
    parser.add_argument("--dataset")
    args = parser.parse_args(argv[1:])
    if args.task == "efficiency":
        if not args.encoder:
            parser.error("--encoder is required")
        measure_efficiency(args.encoder)
        return 0
    _check()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv) or 0)
