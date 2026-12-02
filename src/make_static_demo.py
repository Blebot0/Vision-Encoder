"""Write a static page for the first test image of each dataset.

    python -m src.make_static_demo

The page is results/demo/index.html. Reconstructions and segmentation
predictions are the top-left tile of the qualitative sheets, which is the
first test image. Retrieval neighbors come from each encoder's CSV.
"""

import argparse
import csv
import html
import os
import shutil
import subprocess
import sys

from src.data.manifest import ROOT, abs_path, manifest_path, read_manifest

ENCODER_LABELS = {
    "clip": "CLIP",
    "dinov2": "DINOv2",
    "mae": "MAE",
    "sdvae": "SD-VAE",
}
DATASET_LABELS = {
    "imagenette": "Imagenette",
    "food101": "Food-101",
    "eurosat": "EuroSAT",
    "quickdraw": "QuickDraw",
    "pets": "Pets",
    "voc": "VOC",
    "celebamask": "CelebAMask",
    "kvasir": "Kvasir",
}
DATASETS = (
    "imagenette", "food101", "eurosat", "quickdraw",
    "pets", "voc", "celebamask", "kvasir",
)
ENCODERS = ("clip", "dinov2", "mae", "sdvae")
RECON_METRICS = (("l1", "L1", False), ("lpips", "LPIPS", False))
SEG_METRICS = (("miou", "mIoU", True), ("dice", "Dice", True))
RETR_METRICS = (
    ("knn_acc", "5-NN", True),
    ("recall_at_5", "Recall@5", True),
    ("linear_probe_acc", "probe", True),
)
SEG_DATASETS = ("pets", "voc", "celebamask", "kvasir")
IMAGE_SIZE = 224
# Same project quota as src.cache. Checked only when the Grace `lfs` tool exists.
PROJECT_QUOTA = "229925"
# Eight inputs, 32 reconstructions, 16 predicted masks, 4 targets, 160 neighbors.
INODE_MARGIN = 400
NEEDED_FILES = 230


def _demo_dir():
    return os.path.join(ROOT, "results", "demo")


def _grace_inode_headroom():
    """Return free project inodes on Grace, or None where `lfs` is absent."""
    if shutil.which("lfs") is None:
        return None
    output = subprocess.check_output(
        ["lfs", "quota", "-p", PROJECT_QUOTA, "/scratch"], universal_newlines=True
    )
    for line in output.splitlines():
        parts = line.split()
        if len(parts) >= 8 and parts[0] == "/scratch":
            return int(parts[7]) - int(parts[5])
    raise RuntimeError("could not read project inode quota")


def _image():
    try:
        from PIL import Image
    except ImportError:
        raise SystemExit("Pillow is required: python3 -m pip install pillow")
    return Image


def _sheet_tile(task, encoder, dataset, image_id):
    Image = _image()
    directory = os.path.join(ROOT, "results", "qualitative", task, "%s__%s" % (encoder, dataset))
    with open(os.path.join(directory, "ids.txt")) as handle:
        first = handle.readline().strip()
    if first != image_id:
        raise SystemExit("%s %s %s sheet starts at %s, not %s" % (task, encoder, dataset, first, image_id))
    sheet = Image.open(os.path.join(directory, "sheet.png"))
    return sheet.crop((0, 0, IMAGE_SIZE, IMAGE_SIZE))


def _save_rgb(path, dest):
    Image = _image()
    filename = abs_path(path)
    if not os.path.isfile(filename):
        raise SystemExit("missing image %s" % filename)
    image = Image.open(filename).convert("RGB")
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    image.save(dest, format="PNG")


def _palette_color(class_id):
    red = green = blue = 0
    value = class_id
    for bit in range(8):
        red |= ((value >> 0) & 1) << (7 - bit)
        green |= ((value >> 1) & 1) << (7 - bit)
        blue |= ((value >> 2) & 1) << (7 - bit)
        value >>= 3
    return (red, green, blue)


def _class_id(dataset, pixel):
    value = pixel[0] if isinstance(pixel, tuple) else pixel
    if dataset == "kvasir":
        return 1 if value > 127 else 0
    if dataset == "pets":
        if value == 2:
            return 0
        if value == 1:
            return 1
        return 255
    return int(value)


def _save_mask(dataset, path, dest):
    Image = _image()
    filename = abs_path(path)
    if not os.path.isfile(filename):
        raise SystemExit("missing image %s" % filename)
    image = Image.open(filename)
    if dataset == "kvasir":
        image = image.convert("L")
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.NEAREST)
    colors = []
    for pixel in image.getdata():
        class_id = _class_id(dataset, pixel)
        colors.append((0, 0, 0) if class_id == 255 else _palette_color(class_id))
    painted = Image.new("RGB", image.size)
    painted.putdata(colors)
    painted.save(dest, format="PNG")


def _rows(dataset):
    rows = read_manifest(manifest_path(dataset))
    train = [row for row in rows if row["split"] == "train"]
    test = [row for row in rows if row["split"] == "test"]
    return train, test, {row["image_id"]: row for row in rows}


def _neighbors(encoder, dataset, image_id):
    path = os.path.join(ROOT, "results", "retrieval", "%s__%s.csv" % (encoder, dataset))
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if row.get("query_image_id") == image_id:
            return [row["neighbor_%d" % (index + 1)] for index in range(5)]
    raise SystemExit("no neighbors for %s %s %s" % (encoder, dataset, image_id))


def _pretty(label):
    return (label or "").replace("_", " ")


def _fmt(value):
    return "%.3f" % round(value + 1e-12, 3)


def _metric_row(task, encoder, dataset):
    path = os.path.join(ROOT, "results", task, "%s__%s.csv" % (encoder, dataset))
    with open(path, newline="") as handle:
        return next(csv.DictReader(handle))


def _load_scores(task, dataset, metrics):
    table = {}
    comparable = True
    for encoder in ENCODERS:
        row = _metric_row(task, encoder, dataset)
        if (row.get("label_note") or "") == "constant_class":
            comparable = False
        table[encoder] = {key: float(row[key]) for key, _label, _higher in metrics}
    winners = {}
    for key, _label, higher in metrics:
        if not comparable:
            winners[key] = set()
            continue
        values = {name: table[name][key] for name in ENCODERS}
        target = max(values.values()) if higher else min(values.values())
        winners[key] = {name for name, value in values.items() if abs(value - target) <= 1e-8}
    return table, winners


def _badge(encoder, winners, metrics):
    won = [label for key, label, _higher in metrics if encoder in winners[key]]
    if not won:
        return ""
    if len(won) == len(metrics):
        return "best"
    return "best " + ", ".join(won)


def _score_line(scores, metrics):
    return " · ".join("%s %s" % (label, _fmt(scores[key])) for key, label, _higher in metrics)


def _figure(src, caption, kind="", score="", badge="", encoder=""):
    classes = []
    if kind:
        classes.append(kind)
    if badge:
        classes.append("best")
    attrs = (' class="%s"' % " ".join(classes)) if classes else ""
    if encoder:
        attrs += ' data-encoder="%s"' % encoder
    extra = ""
    if badge:
        extra += ' <span class="badge">%s</span>' % html.escape(badge)
    if score:
        extra += '<span class="score">%s</span>' % html.escape(score)
    safe = html.escape(caption)
    return "<figure%s><img src=\"%s\" alt=\"%s\"><figcaption>%s%s</figcaption></figure>" % (
        attrs, html.escape(src, quote=True), safe, safe, extra,
    )


def _strip(title, figures, note="", row_class="", output=False):
    extra = "<p class=\"hint\">%s</p>" % html.escape(note) if note else ""
    panel = "panel output" if output else "panel"
    row = "row" + ((" " + row_class) if row_class else "")
    return "<div class=\"%s\"><h3>%s</h3>%s<div class=\"%s\">%s</div></div>" % (
        panel, html.escape(title), extra, row, "".join(figures),
    )


def build_dataset(dataset, by_id, write_images=True):
    _train_rows, test_rows, _by_split = _rows(dataset)
    query = test_rows[0]
    image_id = query["image_id"]
    label = query.get("label_name") or ""
    pretty_label = _pretty(label)
    folder = os.path.join(_demo_dir(), dataset)
    if write_images:
        os.makedirs(folder, exist_ok=True)
        _save_rgb(query["path"], os.path.join(folder, "input.png"))
    parts = ["<section id=\"%s\">" % dataset]
    heading = DATASET_LABELS[dataset]
    subtitle = image_id if not pretty_label else "%s · %s" % (image_id, pretty_label)
    parts.append("<h2>%s</h2><p class=\"meta\">%s</p>" % (html.escape(heading), html.escape(subtitle)))
    query_note = "Run the four frozen encoders on this image."
    if dataset == "celebamask":
        query_note = "The retrieval label is the CelebA Male attribute, not a face part."
    parts.append(_strip(
        "Query",
        [_figure("%s/input.png" % dataset, "Input")],
        query_note,
        row_class="single",
    ))
    recon_scores, recon_winners = _load_scores("reconstruction", dataset, RECON_METRICS)
    pictures = []
    for encoder in ENCODERS:
        name = "recon_%s.png" % encoder
        if write_images:
            _sheet_tile("reconstruction", encoder, dataset, image_id).save(os.path.join(folder, name), format="PNG")
        pictures.append(_figure(
            "%s/%s" % (dataset, name),
            ENCODER_LABELS[encoder],
            score=_score_line(recon_scores[encoder], RECON_METRICS),
            badge=_badge(encoder, recon_winners, RECON_METRICS),
            encoder=encoder,
        ))
    parts.append(_strip(
        "Reconstruction", pictures,
        "A green ring is the best test-set score. Lower L1 and LPIPS are better.",
        row_class="recon",
        output=True,
    ))
    if dataset in SEG_DATASETS:
        seg_scores, seg_winners = _load_scores("segmentation", dataset, SEG_METRICS)
        masks = [_figure("%s/seg_target.png" % dataset, "Target")]
        if write_images:
            _save_mask(dataset, query["mask_path"], os.path.join(folder, "seg_target.png"))
        for encoder in ENCODERS:
            name = "seg_%s.png" % encoder
            if write_images:
                _sheet_tile("segmentation", encoder, dataset, image_id).save(os.path.join(folder, name), format="PNG")
            masks.append(_figure(
                "%s/%s" % (dataset, name),
                ENCODER_LABELS[encoder],
                score=_score_line(seg_scores[encoder], SEG_METRICS),
                badge=_badge(encoder, seg_winners, SEG_METRICS),
                encoder=encoder,
            ))
        parts.append(_strip(
            "Segmentation", masks,
            "A green ring is the best test-set score. Higher mIoU and Dice are better. Background is black.",
            output=True,
        ))
    retr_scores, retr_winners = _load_scores("retrieval", dataset, RETR_METRICS)
    neighbor_rows = []
    for encoder in ENCODERS:
        neighbors = []
        for index, neighbor_id in enumerate(_neighbors(encoder, dataset, image_id)):
            row = by_id[neighbor_id]
            name = "neighbor_%s_%d.png" % (encoder, index + 1)
            if write_images:
                _save_rgb(row["path"], os.path.join(folder, name))
            neighbor_label = _pretty(row.get("label_name") or neighbor_id)
            kind = ""
            if dataset != "kvasir" and label:
                kind = "same" if row.get("label_name") == label else "other"
            neighbors.append(_figure("%s/%s" % (dataset, name), neighbor_label, kind))
        badge = _badge(encoder, retr_winners, RETR_METRICS)
        mark = (' <span class="badge">%s</span>' % html.escape(badge)) if badge else ""
        css = " best" if badge else ""
        neighbor_rows.append(
            "<div class=\"neighbor%s\" data-encoder=\"%s\"><h4>%s%s</h4><p class=\"score\">%s</p><div class=\"row\">%s</div></div>" % (
                css,
                encoder,
                ENCODER_LABELS[encoder],
                mark,
                html.escape(_score_line(retr_scores[encoder], RETR_METRICS)),
                "".join(neighbors),
            )
        )
    neighbor_note = "A green caption matches the query label. A rose caption is a different label."
    if dataset == "kvasir":
        neighbor_note = "Every Kvasir image is labeled polyp, so these neighbors are not a comparison."
    else:
        neighbor_note += " A badge is the best test-set score. Higher 5-NN, Recall@5, and linear probe are better."
    parts.append(_strip(
        "Nearest training images", [], neighbor_note, row_class="neighbors", output=True,
    ).replace("<div class=\"row neighbors\"></div>", "".join(neighbor_rows)))
    parts.append("</section>")
    return "".join(parts)


def _page(sections):
    nav = "".join(
        "<button type=\"button\" data-dataset=\"%s\">%s</button>" % (
            name, html.escape(DATASET_LABELS[name]),
        )
        for name in DATASETS
    )
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:image/svg+xml,%%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%%3E%%3Crect width='16' height='16' rx='3' fill='%%231c1c1c'/%%3E%%3C/svg%%3E">
<title>What does a vision encoder actually learn?</title>
<style>
:root { color-scheme: light; }
body { margin: 0; background: #f4f1ea; color: #1c1c1c; font-family: "Iowan Old Style", Palatino, Georgia, serif; }
header, main { width: min(1120px, calc(100%% - 2rem)); margin: 0 auto; }
header { padding: 1.6rem 0 0.4rem; }
h1 { font-size: 1.85rem; line-height: 1.15; margin: 0 0 0.45rem; }
.note, .hint, .meta, figcaption, nav, h3, h4 { font-family: "Avenir Next", "Segoe UI", sans-serif; }
.note { margin: 0; max-width: 46rem; line-height: 1.45; color: #333; }
.controls { position: sticky; top: 0; z-index: 2; display: flex; flex-wrap: wrap; align-items: center; gap: 0.4rem; width: min(1120px, calc(100%% - 2rem)); margin: 0 auto; padding: 0.7rem 0; background: #f4f1ea; box-shadow: 0 0 0 100vmax #f4f1ea; }
.controls button, #run { font: inherit; color: #1c1c1c; border: 1px solid #cfc6b8; border-radius: 999px; padding: 0.25rem 0.7rem; background: #fff; font-size: 0.85rem; cursor: pointer; }
.controls button[aria-pressed="true"] { background: #1c1c1c; color: #fff; border-color: #1c1c1c; }
#run { background: #1b6b3a; color: #fff; border-color: #1b6b3a; margin-left: auto; }
#run:disabled { opacity: 0.55; cursor: progress; }
#status { flex-basis: 100%%; margin: 0.15rem 0 0; color: #444; font-size: 0.9rem; }
section { display: none; padding: 0.2rem 0 1.4rem; }
section.active { display: block; }
section:not(.running):not(.ran) .output { display: none; }
h2 { font-size: 1.45rem; margin: 0.2rem 0 0.15rem; }
.meta, .hint { color: #444; margin: 0.15rem 0 0.7rem; font-size: 0.92rem; }
.panel { background: #fff; border: 1px solid #e4ddd2; border-radius: 12px; padding: 0.85rem 1rem 1rem; margin: 0 0 0.8rem; }
h3 { margin: 0 0 0.55rem; font-size: 0.78rem; letter-spacing: 0.06em; text-transform: uppercase; color: #666; }
h4 { display: flex; flex-wrap: wrap; align-items: center; gap: 0.35rem; margin: 0 0 0.35rem; font-size: 0.95rem; }
.row, .row.recon, .row.seg { display: grid; gap: 0.75rem; align-items: start; }
.row { grid-template-columns: repeat(5, minmax(0, 1fr)); }
.row.recon { grid-template-columns: repeat(4, minmax(0, 1fr)); }
.row.single { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); }
.row.single figure { max-width: 100%%; }
.output [data-encoder] { opacity: 0; transform: translateY(8px); }
.output [data-encoder].shown { opacity: 1; transform: none; transition: opacity .28s ease, transform .28s ease; }
.neighbor { margin-top: 0.95rem; }
.neighbor:first-child { margin-top: 0; }
figure { margin: 0; min-width: 0; }
img { width: 100%%; height: auto; aspect-ratio: 1; object-fit: contain; background: #161616; border-radius: 8px; display: block; }
@media (max-width: 800px) {
  .row, .row.recon, .row.seg, .row.single { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
figcaption { display: flex; flex-wrap: wrap; align-items: baseline; gap: 0.3rem 0.4rem; margin-top: 0.35rem; font-size: 0.75rem; line-height: 1.3; }
.score { flex-basis: 100%%; margin: 0; color: #555; font-size: 0.72rem; }
.badge { margin: 0; padding: 0.05rem 0.4rem; border-radius: 999px; background: #1b6b3a; color: #fff; font-size: 0.65rem; letter-spacing: 0.03em; text-transform: uppercase; }
figure.best img { box-shadow: 0 0 0 3px #1b6b3a; }
.neighbor.best h4 { color: #1b6b3a; }
figure.same figcaption { color: #1b6b3a; }
figure.other figcaption { color: #9a3b3b; }
</style>
</head>
<body>
<header>
<h1>What does a vision encoder actually learn?</h1>
<p class="note">Pick a dataset and run. Each encoder’s readout appears when that encoder finishes. The pictures are the stored results for the first seed-42 test image. A green ring or badge is the best score on that dataset’s whole test set. A green neighbor label matches the query. A rose label does not.</p>
</header>
<div class="controls">
%s
<button type="button" id="run">Run</button>
<p id="status">Choose a dataset, then run the four frozen encoders.</p>
</div>
<main>
%s
</main>
<script>
(function () {
  var order = ["clip", "dinov2", "mae", "sdvae"];
  var labels = {clip: "CLIP", dinov2: "DINOv2", mae: "MAE", sdvae: "SD-VAE"};
  var buttons = document.querySelectorAll(".controls button[data-dataset]");
  var runButton = document.getElementById("run");
  var status = document.getElementById("status");
  var current = null;
  var timer = null;

  function sectionFor(name) {
    return document.getElementById(name);
  }

  function clearOutputs(section) {
    if (!section) return;
    section.classList.remove("running");
    section.classList.remove("ran");
    var nodes = section.querySelectorAll("[data-encoder]");
    for (var i = 0; i < nodes.length; i++) nodes[i].classList.remove("shown");
  }

  function select(name) {
    if (timer) {
      clearInterval(timer);
      timer = null;
    }
    runButton.disabled = false;
    for (var i = 0; i < buttons.length; i++) {
      buttons[i].setAttribute("aria-pressed", buttons[i].getAttribute("data-dataset") === name ? "true" : "false");
    }
    var sections = document.querySelectorAll("main section");
    for (var j = 0; j < sections.length; j++) {
      sections[j].classList.remove("active");
      clearOutputs(sections[j]);
    }
    current = sectionFor(name);
    current.classList.add("active");
    status.textContent = "Ready. Run to fill this dataset’s reconstructions, masks, and neighbors.";
  }

  function finishEncoder(section, name) {
    var nodes = section.querySelectorAll('[data-encoder="' + name + '"]');
    for (var i = 0; i < nodes.length; i++) nodes[i].classList.add("shown");
  }

  function run() {
    if (!current || timer) return;
    clearOutputs(current);
    current.classList.add("running");
    runButton.disabled = true;
    var step = 0;
    status.textContent = "Running " + labels[order[0]] + "…";
    timer = setInterval(function () {
      if (step < order.length) {
        status.textContent = "Running " + labels[order[step]] + "…";
        finishEncoder(current, order[step]);
        step += 1;
        return;
      }
      clearInterval(timer);
      timer = null;
      current.classList.add("ran");
      runButton.disabled = false;
      status.textContent = "Done. These are the stored readouts for this dataset’s first test image.";
    }, 450);
  }

  for (var k = 0; k < buttons.length; k++) {
    buttons[k].addEventListener("click", function (event) {
      select(event.currentTarget.getAttribute("data-dataset"));
    });
  }
  runButton.addEventListener("click", run);
  select("imagenette");
})();
</script>
</body>
</html>
""" % (nav, "".join(sections))


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--html-only", action="store_true")
    args = parser.parse_args(argv[1:])
    if not args.html_only:
        headroom = _grace_inode_headroom()
        if headroom is not None:
            needed = NEEDED_FILES + INODE_MARGIN
            print("inode headroom %d needed %d" % (headroom, needed))
            if headroom < needed:
                raise SystemExit("inode headroom %d is below %d" % (headroom, needed))
    os.makedirs(_demo_dir(), exist_ok=True)
    sections = []
    for dataset in DATASETS:
        _train, _test, by_id = _rows(dataset)
        sections.append(build_dataset(dataset, by_id, write_images=not args.html_only))
        print("wrote %s" % dataset)
    path = os.path.join(_demo_dir(), "index.html")
    with open(path, "w") as handle:
        handle.write(_page(sections))
    print("wrote %s" % path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv) or 0)
