"""Write one result CSV per run. This is the only results writer."""

import argparse
import csv
import os
import shutil
import sys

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
        raise SystemExit("efficiency timing is not implemented yet")
    _check()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv) or 0)
