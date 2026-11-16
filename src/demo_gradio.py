"""Upload an image and compare the four frozen encoders.

    python -m src.demo_gradio --check
    python -m src.demo_gradio

The dataset chooses the trained reconstruction, segmentation, and retrieval
heads, and the training images used as neighbors. Pets, VOC, CelebAMask, and
Kvasir are the segmentation datasets.
"""

import argparse
import csv
import sys

import numpy as np
import torch
from PIL import Image

from src.data.datasets import (
    SEG_CLASSES,
    cache_file,
    load_cached_map,
    load_rgb,
    num_retrieval_classes,
    split_rows,
)
from src.data.manifest import ROOT
from src.encoders import ENCODER_NAMES, IMAGE_SIZE, build_encoder
from src.evaluate import result_path
from src.heads import build_head

DATASETS = ("pets", "voc", "celebamask", "kvasir")
DATASET_LABELS = {
    "pets": "Pets",
    "voc": "VOC",
    "celebamask": "CelebAMask",
    "kvasir": "Kvasir",
}
ENCODER_LABELS = {
    "clip": "CLIP",
    "dinov2": "DINOv2",
    "mae": "MAE",
    "sdvae": "SD-VAE",
}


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
    import os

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


def _native(encoder, dataset, rows, device):
    maps = []
    for row in rows:
        maps.append(load_cached_map(cache_file(encoder, dataset, row["image_id"])))
    return torch.stack(maps, dim=0).to(device)


def _image_tensor(image):
    if isinstance(image, torch.Tensor):
        if image.ndim == 3:
            image = image.unsqueeze(0)
        return image.float()
    picture = Image.fromarray(np.asarray(image)).convert("RGB")
    picture = picture.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    array = np.asarray(picture, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)


def _to_pil_recon(prediction):
    array = ((prediction.clamp(-1.0, 1.0) + 1.0) * 127.5).round().byte().cpu().numpy()
    return Image.fromarray(np.transpose(array, (1, 2, 0)), mode="RGB")


def _to_pil_mask(labels):
    color = PALETTE[labels.cpu().numpy()]
    return Image.fromarray(color, mode="RGB")


class ComparisonDemo:
    def __init__(self, device):
        self.device = device
        self.encoders = {}
        self.heads = {}
        self.banks = {}

    def encoder(self, name):
        if name not in self.encoders:
            print("loading encoder %s" % name, flush=True)
            self.encoders[name] = build_encoder(name).to(self.device)
        return self.encoders[name]

    def head(self, task, encoder, dataset):
        key = (task, encoder, dataset)
        if key not in self.heads:
            self.heads[key] = _load_head(task, encoder, dataset, self.device)
        return self.heads[key]

    def bank(self, encoder, dataset):
        key = (encoder, dataset)
        if key in self.banks:
            return self.banks[key]
        train_rows, _test_rows = split_rows(dataset)
        head = self.head("retrieval", encoder, dataset)
        vectors = []
        with torch.inference_mode():
            for start in range(0, len(train_rows), 32):
                batch = train_rows[start:start + 32]
                native = _native(encoder, dataset, batch, self.device)
                _pooled, normalized, _logits = head(native)
                vectors.append(normalized.cpu())
        self.banks[key] = (torch.cat(vectors, dim=0), train_rows)
        print("cached %s %s neighbors (%d)" % (encoder, dataset, len(train_rows)), flush=True)
        return self.banks[key]

    def prepare(self, dataset):
        if dataset not in DATASETS:
            raise ValueError("segmentation dataset required, got %s" % dataset)
        for name in ENCODER_NAMES:
            self.encoder(name)
            self.head("reconstruction", name, dataset)
            self.head("segmentation", name, dataset)
            self.bank(name, dataset)

    def run(self, image, dataset):
        batch = _image_tensor(image).to(self.device)
        reconstructions = []
        masks = []
        neighbors = []
        with torch.inference_mode():
            for name in ENCODER_NAMES:
                native = self.encoder(name)(batch)
                prediction = self.head("reconstruction", name, dataset)(native)[0]
                labels = self.head("segmentation", name, dataset)(native).argmax(dim=1)[0]
                _pooled, normalized, _logits = self.head("retrieval", name, dataset)(native)
                vectors, rows = self.bank(name, dataset)
                _scores, index = (normalized.cpu() @ vectors.t()).topk(5, dim=1, largest=True)
                found = []
                for item in index[0].tolist():
                    row = rows[int(item)]
                    picture = _image_tensor(load_rgb(row["path"]))[0]
                    caption = row.get("label_name") or row["image_id"]
                    found.append((picture_to_pil(picture), caption, row["image_id"]))
                reconstructions.append((ENCODER_LABELS[name], _to_pil_recon(prediction)))
                masks.append((ENCODER_LABELS[name], _to_pil_mask(labels)))
                neighbors.append((ENCODER_LABELS[name], found))
        return reconstructions, masks, neighbors


def picture_to_pil(tensor):
    array = (tensor.clamp(0, 1) * 255.0).round().byte().permute(1, 2, 0).numpy()
    return Image.fromarray(array, mode="RGB")


def _csv_neighbors(encoder, dataset, image_id):
    path = result_path("retrieval", encoder, dataset)
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("query_image_id") == image_id:
                return [row["neighbor_%d" % (index + 1)] for index in range(5)]
    raise SystemExit("no stored neighbors for %s %s %s" % (encoder, dataset, image_id))


def check(dataset="pets"):
    if not torch.cuda.is_available():
        raise SystemExit("demo check needs a GPU")
    _train_rows, test_rows = split_rows(dataset)
    query = test_rows[0]
    demo = ComparisonDemo("cuda")
    demo.prepare(dataset)
    reconstructions, masks, neighbors = demo.run(load_rgb(query["path"]), dataset)
    if len(reconstructions) != 4 or len(masks) != 4 or len(neighbors) != 4:
        raise SystemExit("expected four encoders")
    for _label, image in reconstructions + masks:
        if image.size != (IMAGE_SIZE, IMAGE_SIZE):
            raise SystemExit("image size %s" % (image.size,))
    for name, (_label, found) in zip(ENCODER_NAMES, neighbors):
        if len(found) != 5:
            raise SystemExit("%s neighbor count %d" % (name, len(found)))
        got = [item[2] for item in found]
        stored = _csv_neighbors(name, dataset, query["image_id"])
        if got != stored:
            raise SystemExit("%s neighbors %s != stored %s" % (name, got, stored))
        print("%s neighbors match %s" % (name, query["image_id"]), flush=True)
    print("demo check ok", flush=True)
    return 0


def serve(port):
    import gradio as gr

    demo = ComparisonDemo("cuda" if torch.cuda.is_available() else "cpu")
    for dataset in DATASETS:
        demo.prepare(dataset)
    labels = [DATASET_LABELS[name] for name in DATASETS]
    lookup = {DATASET_LABELS[name]: name for name in DATASETS}

    def predict(image, dataset_label):
        if image is None:
            raise gr.Error("Upload an image.")
        dataset = lookup[dataset_label]
        reconstructions, masks, neighbors = demo.run(image, dataset)
        neighbor_gallery = []
        for encoder_label, found in neighbors:
            for _picture, caption, _image_id in found:
                neighbor_gallery.append((_picture, "%s · %s" % (encoder_label, caption)))
        return (
            [(picture, label) for label, picture in reconstructions],
            [(picture, label) for label, picture in masks],
            neighbor_gallery,
        )

    with gr.Blocks(title="Vision encoder comparison") as app:
        gr.Markdown(
            "Upload an image. The dataset chooses the trained heads and the "
            "training images used as neighbors."
        )
        with gr.Row():
            image = gr.Image(type="numpy", label="Image")
            dataset = gr.Dropdown(choices=labels, value="Pets", label="Dataset")
        gr.Button("Run").click(
            predict,
            inputs=[image, dataset],
            outputs=[
                gr.Gallery(label="Reconstruction", columns=4),
                gr.Gallery(label="Segmentation", columns=4),
                gr.Gallery(label="Nearest training images", columns=5),
            ],
        )
    app.launch(server_name="0.0.0.0", server_port=port)


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--dataset", default="pets", choices=DATASETS)
    parser.add_argument("--port", type=int, default=18760)
    args = parser.parse_args(argv[1:])
    if args.check:
        return check(args.dataset)
    serve(args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv) or 0)
