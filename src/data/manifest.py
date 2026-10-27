"""Seed-42 manifests: 500 images, 400 train / 100 test.

Build:
    python -m src.data.manifest build
    python -m src.data.manifest check
    python -m src.data.manifest self-check
"""

import ast
import csv
import os
import random
import re
import struct
import sys

from src.data.pngutil import histogram, write_gray_png

SEED = 42
N_TOTAL = 500
N_TRAIN = 400
N_TEST = 100

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW = os.path.join(ROOT, "data", "raw")
MANIFESTS = os.path.join(ROOT, "data", "manifests")

QUICKDRAW_CLASSES = [
    "airplane", "apple", "bicycle", "bird", "car",
    "cat", "dog", "fish", "flower", "house",
]

IMAGENETTE_CLASSES = [
    ("n01440764", "tench"),
    ("n02102040", "English springer"),
    ("n02979186", "cassette player"),
    ("n03000684", "chain saw"),
    ("n03028079", "church"),
    ("n03394916", "French horn"),
    ("n03417042", "garbage truck"),
    ("n03425413", "gas pump"),
    ("n03445777", "golf ball"),
    ("n03888257", "parachute"),
]

EUROSAT_CLASSES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
]

VOC_NAMES = [
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car",
    "cat", "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]

CELEBA_PARTS = [
    "skin", "nose", "eye_g", "l_eye", "r_eye", "l_brow", "r_brow", "l_ear", "r_ear",
    "mouth", "u_lip", "l_lip", "hair", "hat", "ear_r", "neck_l", "neck", "cloth",
]

SOURCES = {
    "imagenette": "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz",
    "food101": "https://s3.amazonaws.com/fast-ai-imageclas/food-101.tgz",
    "eurosat": "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip",
    "quickdraw": "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/<class>.npy",
    "pets": "https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz",
    "voc": "http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar",
    "celebamask": "https://huggingface.co/datasets/RichardErkhov/celebamask-hq/resolve/main/CelebAMask-HQ.zip",
    "kvasir": "https://datasets.simula.no/downloads/kvasir-seg.zip",
}

DATASETS = list(SOURCES.keys())
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".JPEG", ".JPG", ".PNG")


def main(argv):
    command = argv[1] if len(argv) > 1 else "build"
    if command == "self-check":
        self_check()
        return 0
    if command == "build":
        names = argv[2:] or DATASETS
        for name in names:
            rows = BUILDERS[name]()
            write_manifest(name, rows)
            errors = check_rows(name, rows, require_files=True)
            if errors:
                raise SystemExit("%s check failed:\n%s" % (name, "\n".join(errors)))
            print("wrote %s (%d rows)" % (manifest_path(name), len(rows)))
        return 0
    if command == "extract-celeba":
        extract_celeba()
        return 0
    if command == "extract-food":
        extract_food()
        return 0
    if command == "extract-eurosat":
        extract_eurosat()
        return 0
    if command == "extract-voc":
        extract_voc()
        return 0
    if command == "check":
        names = argv[2:] or DATASETS
        failed = False
        for name in names:
            rows = read_manifest(manifest_path(name))
            errors = check_rows(name, rows, require_files=True)
            if errors:
                failed = True
                print("%s FAIL" % name)
                for err in errors:
                    print("  " + err)
            else:
                print("%s ok" % name)
        return 1 if failed else 0
    raise SystemExit(
        "usage: python -m src.data.manifest [build|check|self-check|extract-celeba|extract-food|extract-eurosat|extract-voc] [dataset ...]"
    )


def manifest_path(name):
    return os.path.join(MANIFESTS, name + ".csv")


def counts_path(name):
    return os.path.join(MANIFESTS, name + "_counts.txt")


def write_manifest(name, rows):
    os.makedirs(MANIFESTS, exist_ok=True)
    path = manifest_path(name)
    with open(path, "w", newline="") as handle:
        handle.write("# source: %s\n" % SOURCES[name])
        writer = csv.DictWriter(handle, fieldnames=["image_id", "split", "path", "mask_path", "label", "label_name"])
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "image_id": row["image_id"],
                "split": row["split"],
                "path": rel(row["path"]),
                "mask_path": rel(row["mask_path"]) if row.get("mask_path") else "",
                "label": row["label"],
                "label_name": row["label_name"],
            })
    write_counts(name, rows)


def write_counts(name, rows):
    buckets = {}
    for row in rows:
        buckets.setdefault(row["label_name"], {"train": 0, "test": 0})
        buckets[row["label_name"]][row["split"]] += 1
    lines = [
        "dataset: %s" % name,
        "source: %s" % SOURCES[name],
        "seed: %d" % SEED,
        "n_train: %d" % sum(1 for row in rows if row["split"] == "train"),
        "n_test: %d" % sum(1 for row in rows if row["split"] == "test"),
        "class\ttrain\ttest\ttotal",
    ]
    for label_name in sorted(buckets):
        train = buckets[label_name]["train"]
        test = buckets[label_name]["test"]
        lines.append("%s\t%d\t%d\t%d" % (label_name, train, test, train + test))
    note = rows[0].get("note") if rows else None
    if note:
        lines.append("note: %s" % note)
    with open(counts_path(name), "w") as handle:
        handle.write("\n".join(lines) + "\n")


def read_manifest(path):
    rows = []
    with open(path, newline="") as handle:
        lines = [line for line in handle if not line.startswith("#")]
    reader = csv.DictReader(lines)
    for row in reader:
        row["label"] = int(row["label"])
        rows.append(row)
    return rows


def check_rows(name, rows, require_files):
    errors = []
    train = [row for row in rows if row["split"] == "train"]
    test = [row for row in rows if row["split"] == "test"]
    if len(rows) != N_TOTAL or len(train) != N_TRAIN or len(test) != N_TEST:
        errors.append("expected 400/100, found train=%d test=%d" % (len(train), len(test)))
    ids = [row["image_id"] for row in rows]
    if len(ids) != len(set(ids)):
        errors.append("duplicate image_id")
    if require_files:
        for row in rows:
            if not os.path.isfile(abs_path(row["path"])):
                errors.append("missing image %s" % row["path"])
                break
            if row.get("mask_path") and not os.path.isfile(abs_path(row["mask_path"])):
                errors.append("missing mask %s" % row["mask_path"])
                break
    train_labels = set(row["label_name"] for row in train)
    test_labels = set(row["label_name"] for row in test)
    if name in ("pets", "voc") and not test_labels <= train_labels:
        errors.append("test label absent from train: %s" % sorted(test_labels - train_labels))
    if name == "quickdraw":
        bad = sorted(set(row["label_name"] for row in rows) - set(QUICKDRAW_CLASSES))
        if bad:
            errors.append("unexpected QuickDraw class %s" % bad)
    if name == "voc":
        for split_name, split_rows in (("train", train), ("test", test)):
            present = set(row["label"] for row in split_rows)
            missing = [idx for idx in range(1, 21) if idx not in present]
            if missing:
                errors.append("VOC %s missing classes %s" % (split_name, missing))
    if name == "celebamask" and require_files:
        for split_name, split_rows in (("train", train), ("test", test)):
            present = set()
            for row in split_rows:
                present.update(part_ids(abs_path(row["mask_path"])))
            missing = [idx for idx in range(0, 19) if idx not in present]
            if missing:
                errors.append("CelebAMask %s missing part ids %s" % (split_name, missing))
    return errors


def part_ids(path):
    return set(histogram(path))


def rel(path):
    return os.path.relpath(path, ROOT)


def abs_path(path):
    if os.path.isabs(path):
        return path
    return os.path.join(ROOT, path)


def record(image_id, path, mask_path, label, label_name):
    return {
        "image_id": image_id,
        "path": path,
        "mask_path": mask_path or "",
        "label": label,
        "label_name": label_name,
    }


def assign(by_name, n_images, n_test, labels, seed):
    rng = random.Random(seed)
    rows = []
    for name in sorted(by_name):
        pool = list(by_name[name])
        need = n_images[name]
        if len(pool) < need:
            raise SystemExit("%s has %d images, need %d" % (name, len(pool), need))
        rng.shuffle(pool)
        chosen = pool[:need]
        for index, row in enumerate(chosen):
            row["split"] = "test" if index < n_test[name] else "train"
            row["label"] = labels[name]
            row["label_name"] = name
            rows.append(row)
    return rows


def food_plan(class_names, seed):
    rng = random.Random(seed)
    order = list(class_names)
    rng.shuffle(order)
    short = order[:5]
    regular = order[5:]
    train_only = short[0]
    n_images = {}
    n_test = {}
    for name in short:
        n_images[name] = 4
        n_test[name] = 0 if name == train_only else 1
    for name in regular:
        n_images[name] = 5
        n_test[name] = 1
    return n_images, n_test, train_only


def pets_plan(class_names, seed):
    if len(class_names) != 37:
        raise SystemExit("expected 37 pet breeds, found %d" % len(class_names))
    rng = random.Random(seed)
    by_count = list(class_names)
    rng.shuffle(by_count)
    n_images = {}
    for index, name in enumerate(by_count):
        n_images[name] = 14 if index < 19 else 13
    by_test = list(class_names)
    rng.shuffle(by_test)
    n_test = {}
    for index, name in enumerate(by_test):
        n_test[name] = 3 if index < 26 else 2
    return n_images, n_test


def voc_select(by_class, seed):
    rng = random.Random(seed)
    chosen = {}
    rest = {}
    for class_id in range(1, 21):
        pool = list(by_class.get(class_id, []))
        if len(pool) < 2:
            raise SystemExit("VOC class %d has %d images with that dominant label" % (class_id, len(pool)))
        rng.shuffle(pool)
        chosen[class_id] = pool[:2]
        rest[class_id] = pool[2:]
    order = list(range(1, 21))
    rng.shuffle(order)
    need = N_TOTAL - 40
    while need > 0:
        moved = False
        for class_id in order:
            if rest[class_id]:
                chosen[class_id].append(rest[class_id].pop())
                need -= 1
                moved = True
                if need == 0:
                    break
        if not moved:
            raise SystemExit("VOC does not have 500 images with a foreground class")
    n_test = {class_id: 1 for class_id in range(1, 21)}
    extra = N_TEST - 20
    while extra > 0:
        moved = False
        for class_id in order:
            if n_test[class_id] < len(chosen[class_id]) - 1:
                n_test[class_id] += 1
                extra -= 1
                moved = True
                if extra == 0:
                    break
        if not moved:
            raise SystemExit("cannot keep every VOC class in train while filling 100 test images")
    rows = []
    for class_id in range(1, 21):
        items = chosen[class_id]
        rng.shuffle(items)
        for index, row in enumerate(items):
            row["split"] = "test" if index < n_test[class_id] else "train"
            row["label"] = class_id
            row["label_name"] = VOC_NAMES[class_id]
            rows.append(row)
    return rows


def celeba_select(records, seed):
    required = set(range(0, 19))
    rng = random.Random(seed)
    pool = list(records)
    rng.shuffle(pool)
    if len(pool) < N_TOTAL:
        raise SystemExit("CelebAMask has %d usable images" % len(pool))
    selected = pool[:N_TOTAL]
    rest = pool[N_TOTAL:]
    rng.shuffle(selected)
    test = selected[:N_TEST]
    train = selected[N_TEST:]

    def present(rows):
        found = set()
        for row in rows:
            found.update(row["parts"])
        return found

    def sole(rows, row, part):
        return sum(1 for other in rows if part in other["parts"]) == 1 and part in row["parts"]

    def movable(rows, row):
        for part in row["parts"]:
            if part in required and sole(rows, row, part):
                return False
        return True

    for _step in range(100000):
        miss_test = sorted(required - present(test))
        miss_train = sorted(required - present(train))
        if not miss_test and not miss_train:
            for row in train:
                row["split"] = "train"
                row.pop("parts", None)
            for row in test:
                row["split"] = "test"
                row.pop("parts", None)
            return train + test
        target = test if miss_test else train
        other = train if miss_test else test
        part = (miss_test or miss_train)[0]
        donor = None
        for row in other:
            if part in row["parts"] and movable(other, row):
                donor = row
                break
        if donor is None:
            for row in rest:
                if part in row["parts"]:
                    donor = row
                    rest.remove(row)
                    break
        if donor is None:
            raise SystemExit("no CelebAMask image contains part %d" % part)
        receiver = None
        for row in target:
            if movable(target, row):
                receiver = row
                break
        if receiver is None:
            raise SystemExit("CelebAMask split cannot move an image without dropping a part")
        target.remove(receiver)
        if donor in other:
            other.remove(donor)
            other.append(receiver)
        else:
            rest.append(receiver)
        target.append(donor)
    raise SystemExit("CelebAMask part repair did not finish")


def build_imagenette():
    root = first_dir(os.path.join(RAW, "imagenette"), "imagenette2-320")
    by_name = {}
    labels = {}
    for index, (wnid, name) in enumerate(IMAGENETTE_CLASSES):
        labels[name] = index
        paths = []
        for split in ("train", "val"):
            folder = os.path.join(root, split, wnid)
            paths.extend(list_images(folder))
        if not paths:
            raise SystemExit("missing imagenette class %s" % wnid)
        by_name[name] = [record(os.path.splitext(os.path.basename(path))[0], path, "", index, name) for path in paths]
    n_images = {name: 50 for name in labels}
    n_test = {name: 10 for name in labels}
    return assign(by_name, n_images, n_test, labels, SEED)


def build_food():
    root = find_images_root(os.path.join(RAW, "food101"))
    classes = sorted(entry for entry in os.listdir(root) if os.path.isdir(os.path.join(root, entry)) and not entry.startswith("."))
    if len(classes) != 101:
        raise SystemExit("expected 101 Food-101 classes, found %d in %s" % (len(classes), root))
    labels = {name: index for index, name in enumerate(classes)}
    by_name = {}
    for name in classes:
        paths = list_images(os.path.join(root, name))
        by_name[name] = [record("%s/%s" % (name, os.path.splitext(os.path.basename(path))[0]), path, "", labels[name], name) for path in paths]
    n_images, n_test, train_only = food_plan(classes, SEED)
    rows = assign(by_name, n_images, n_test, labels, SEED)
    for row in rows:
        row["note"] = "train-only class: %s" % train_only
    return rows


def build_eurosat():
    root = find_class_root(os.path.join(RAW, "eurosat"), EUROSAT_CLASSES)
    labels = {name: index for index, name in enumerate(EUROSAT_CLASSES)}
    by_name = {}
    for name in EUROSAT_CLASSES:
        paths = list_images(os.path.join(root, name))
        by_name[name] = [record(os.path.splitext(os.path.basename(path))[0], path, "", labels[name], name) for path in paths]
    n_images = {name: 50 for name in EUROSAT_CLASSES}
    n_test = {name: 10 for name in EUROSAT_CLASSES}
    return assign(by_name, n_images, n_test, labels, SEED)


def build_quickdraw():
    labels = {name: index for index, name in enumerate(QUICKDRAW_CLASSES)}
    by_name = {}
    out_root = os.path.join(RAW, "quickdraw", "images")
    rng = random.Random(SEED)
    for name in QUICKDRAW_CLASSES:
        npy_path = os.path.join(RAW, "quickdraw", name + ".npy")
        if not os.path.isfile(npy_path):
            raise SystemExit("missing %s" % npy_path)
        offset, count = npy_bitmap_meta(npy_path)
        if count < 50:
            raise SystemExit("%s has %d drawings" % (name, count))
        indices = list(range(count))
        rng.shuffle(indices)
        chosen = indices[:50]
        folder = os.path.join(out_root, name)
        os.makedirs(folder, exist_ok=True)
        rows = []
        with open(npy_path, "rb") as handle:
            for draw_index in chosen:
                handle.seek(offset + draw_index * 784)
                pixels = handle.read(784)
                image_id = "%s/%d" % (name, draw_index)
                path = os.path.join(folder, "%d.png" % draw_index)
                write_gray_png(path, 28, 28, pixels)
                rows.append(record(image_id, path, "", labels[name], name))
        by_name[name] = rows
    n_images = {name: 50 for name in QUICKDRAW_CLASSES}
    n_test = {name: 10 for name in QUICKDRAW_CLASSES}
    # The drawings are already a seed-42 sample. Keep that order and mark the first 10 as test.
    rows = []
    for name in QUICKDRAW_CLASSES:
        for index, row in enumerate(by_name[name]):
            row["split"] = "test" if index < n_test[name] else "train"
            rows.append(row)
    return rows


def build_pets():
    root = os.path.join(RAW, "pets")
    image_root = first_dir(root, "images")
    trimap_root = first_dir(root, "trimaps")
    by_name = {}
    for dirpath, _dirs, files in os.walk(image_root):
        for filename in files:
            if not filename.lower().endswith((".jpg", ".jpeg")):
                continue
            match = re.match(r"(.+)_\d+\.(jpg|jpeg)$", filename, re.IGNORECASE)
            if not match:
                continue
            breed = match.group(1)
            stem = os.path.splitext(filename)[0]
            mask = os.path.join(trimap_root, stem + ".png")
            if not os.path.isfile(mask):
                continue
            path = os.path.join(dirpath, filename)
            by_name.setdefault(breed, []).append(record(stem, path, mask, 0, breed))
    breeds = sorted(by_name)
    n_images, n_test = pets_plan(breeds, SEED)
    labels = {name: index for index, name in enumerate(breeds)}
    return assign(by_name, n_images, n_test, labels, SEED)


def build_voc():
    root = find_named_dir(os.path.join(RAW, "voc"), "VOC2012")
    ids_path = os.path.join(root, "ImageSets", "Segmentation", "train.txt")
    with open(ids_path) as handle:
        image_ids = [line.strip() for line in handle if line.strip()]
    by_class = {class_id: [] for class_id in range(1, 21)}
    for image_id in image_ids:
        image = os.path.join(root, "JPEGImages", image_id + ".jpg")
        mask = os.path.join(root, "SegmentationClass", image_id + ".png")
        counts = histogram(mask)
        dominant = None
        dominant_count = -1
        for class_id, count in counts.items():
            if class_id < 1 or class_id > 20:
                continue
            if count > dominant_count:
                dominant = class_id
                dominant_count = count
        if dominant is None:
            continue
        by_class[dominant].append(record(image_id, image, mask, dominant, VOC_NAMES[dominant]))
    return voc_select(by_class, SEED)


def build_celeba():
    root = os.path.join(RAW, "celebamask")
    male = read_male_column(find_attribute_file(root))
    part_index = {name: index + 1 for index, name in enumerate(CELEBA_PARTS)}
    images = {}
    parts = {}
    part_paths = {}
    for dirpath, _dirs, files in os.walk(root):
        if os.path.basename(dirpath) == "merged":
            continue
        for filename in files:
            full = os.path.join(dirpath, filename)
            stem, ext = os.path.splitext(filename)
            if ext.lower() in (".jpg", ".jpeg") and stem.isdigit():
                images[int(stem)] = full
                continue
            match = re.match(r"(\d+)_(.+)\.png$", filename, re.IGNORECASE)
            if not match:
                continue
            part_name = match.group(2).lower()
            if part_name not in part_index:
                continue
            image_key = int(match.group(1))
            parts.setdefault(image_key, set()).add(part_index[part_name])
            part_paths[(image_key, part_name)] = full
    records = []
    merged_root = os.path.join(root, "merged")
    os.makedirs(merged_root, exist_ok=True)
    for image_key, path in sorted(images.items()):
        if image_key not in male:
            continue
        present = set(parts.get(image_key, ()))
        present.add(0)
        label = 1 if male[image_key] == 1 else 0
        records.append({
            "image_id": str(image_key),
            "path": path,
            "mask_path": os.path.join(merged_root, "%d.png" % image_key),
            "label": label,
            "label_name": "male" if label == 1 else "female",
            "parts": present,
            "image_key": image_key,
        })
    fixed = read_fixed_split()
    if fixed is None:
        rows = celeba_select(records, SEED)
    else:
        by_key = {row["image_key"]: row for row in records}
        missing = [image_key for image_key in fixed if image_key not in by_key]
        if missing:
            raise SystemExit("fixed split image %s is not on disk" % missing[:5])
        rows = []
        for image_key, split in fixed.items():
            row = by_key[image_key]
            row["split"] = split
            rows.append(row)
    for row in rows:
        write_merged_mask(part_paths, row["image_key"], row["mask_path"])
        row.pop("image_key", None)
    return rows


def fixed_split_path():
    return os.path.join(RAW, "celebamask", "fixed_split.txt")


def read_fixed_split():
    path = fixed_split_path()
    if not os.path.isfile(path):
        return None
    splits = {}
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            image_id, split = line.split()
            splits[int(image_id)] = split
    if len(splits) != N_TOTAL:
        raise SystemExit("fixed_split.txt has %d ids, need %d" % (len(splits), N_TOTAL))
    n_test = sum(1 for split in splits.values() if split == "test")
    if n_test != N_TEST:
        raise SystemExit("fixed_split.txt has %d test ids" % n_test)
    return splits


def write_fixed_split(rows):
    path = fixed_split_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as handle:
        handle.write("# image_id split\n")
        for row in rows:
            handle.write("%s %s\n" % (row["image_id"], row["split"]))


def extract_celeba():
    """Choose the seed-42 CelebAMask sample from the zip index, then extract only those files.

    The full image set does not fit beside the archive under the scratch quota.
    fixed_split.txt keeps that full-pool draw stable after the zip is deleted.
    """
    import zipfile
    archive_path = os.path.join(RAW, "archives", "CelebAMask-HQ.zip")
    if not os.path.isfile(archive_path):
        raise SystemExit("missing %s" % archive_path)
    dest = os.path.join(RAW, "celebamask")
    os.makedirs(dest, exist_ok=True)
    attr_name = "CelebAMask-HQ/CelebAMask-HQ-attribute-anno.txt"
    part_index = {name: index + 1 for index, name in enumerate(CELEBA_PARTS)}
    images = {}
    parts = {}
    part_members = {}
    with zipfile.ZipFile(archive_path) as archive:
        archive.extract(attr_name, dest)
        male = read_male_column(os.path.join(dest, attr_name))
        for info in archive.infolist():
            name = info.filename
            base = os.path.basename(name)
            if base.startswith("._") or base == ".DS_Store":
                continue
            stem, ext = os.path.splitext(base)
            if ext.lower() in (".jpg", ".jpeg") and stem.isdigit() and "CelebA-HQ-img" in name:
                images[int(stem)] = name
                continue
            match = re.match(r"(\d+)_(.+)\.png$", base, re.IGNORECASE)
            if not match or "mask-anno" not in name:
                continue
            part_name = match.group(2).lower()
            if part_name not in part_index:
                continue
            image_key = int(match.group(1))
            parts.setdefault(image_key, set()).add(part_index[part_name])
            part_members[(image_key, part_name)] = name
        records = []
        for image_key in sorted(images):
            if image_key not in male or image_key not in parts:
                continue
            present = set(parts[image_key])
            present.add(0)
            label = 1 if male[image_key] == 1 else 0
            records.append({
                "image_id": str(image_key),
                "path": images[image_key],
                "mask_path": "",
                "label": label,
                "label_name": "male" if label == 1 else "female",
                "parts": present,
                "image_key": image_key,
            })
        print("celeba pool %d of %d images" % (len(records), len(images)))
        rows = celeba_select(records, SEED)
        wanted = set()
        for row in rows:
            image_key = row["image_key"]
            wanted.add(images[image_key])
            for part_name in CELEBA_PARTS:
                member = part_members.get((image_key, part_name))
                if member:
                    wanted.add(member)
        print("extracting %d files" % len(wanted))
        for info in archive.infolist():
            if info.filename in wanted:
                archive.extract(info, dest)
                wanted.remove(info.filename)
        if wanted:
            raise SystemExit("zip missing %d members, e.g. %s" % (len(wanted), next(iter(wanted))))
    write_fixed_split(rows)
    print("wrote %s" % fixed_split_path())


def extract_food():
    """Keep a seed-42 image sample from each Food-101 class, then drop the rest."""
    import collections
    import shutil
    import tarfile
    archive_path = os.path.join(RAW, "archives", "food-101.tgz")
    if not os.path.isfile(archive_path):
        raise SystemExit("missing %s" % archive_path)
    by_class = collections.defaultdict(list)
    with tarfile.open(archive_path, "r|gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            parts = member.name.split("/")
            if any(part.startswith("._") for part in parts):
                continue
            if len(parts) < 4 or parts[-3] != "images":
                continue
            if not parts[-1].lower().endswith((".jpg", ".jpeg")):
                continue
            by_class[parts[-2]].append(member.name)
    classes = sorted(by_class)
    if len(classes) != 101:
        raise SystemExit("expected 101 Food-101 classes, found %d" % len(classes))
    n_images, _n_test, train_only = food_plan(classes, SEED)
    wanted = set()
    for name in classes:
        pool = sorted(set(by_class[name]))
        if len(pool) < n_images[name]:
            raise SystemExit("%s has %d images" % (name, len(pool)))
        rng = random.Random(SEED)
        rng.shuffle(pool)
        wanted.update(pool[:n_images[name]])
    print("food train-only class %s, selected %d" % (train_only, len(wanted)))
    dest = os.path.join(RAW, "food101")
    shutil.rmtree(dest, ignore_errors=True)
    os.makedirs(dest)
    with tarfile.open(archive_path, "r|gz") as tar:
        for member in tar:
            if member.name in wanted:
                tar.extract(member, dest)
                wanted.remove(member.name)
    if wanted:
        raise SystemExit("food archive missing %d members" % len(wanted))
    print("extracted food sample")


def extract_eurosat():
    """Keep 50 seed-42 images from each EuroSAT class."""
    import shutil
    import zipfile
    archive_path = os.path.join(RAW, "archives", "EuroSAT_RGB.zip")
    if not os.path.isfile(archive_path):
        raise SystemExit("missing %s" % archive_path)
    by_class = {name: [] for name in EUROSAT_CLASSES}
    dest = os.path.join(RAW, "eurosat")
    staging = os.path.join(RAW, "eurosat_sample")
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            name = info.filename
            if not name.lower().endswith((".jpg", ".jpeg")):
                continue
            label = name.split("/")[-2]
            if label in by_class:
                by_class[label].append(name)
        wanted = set()
        for label in EUROSAT_CLASSES:
            pool = sorted(by_class[label])
            if len(pool) < 50:
                raise SystemExit("%s has %d images" % (label, len(pool)))
            rng = random.Random(SEED)
            rng.shuffle(pool)
            wanted.update(pool[:50])
        if os.path.isdir(staging):
            shutil.rmtree(staging)
        os.makedirs(staging)
        for info in archive.infolist():
            if info.filename in wanted:
                archive.extract(info, staging)
                wanted.remove(info.filename)
    if wanted:
        raise SystemExit("EuroSAT zip missing %d members" % len(wanted))
    old = os.path.join(dest, "EuroSAT_RGB")
    if os.path.isdir(old):
        shutil.rmtree(old)
    os.makedirs(dest, exist_ok=True)
    shutil.move(os.path.join(staging, "EuroSAT_RGB"), old)
    shutil.rmtree(staging, ignore_errors=True)
    print("extracted eurosat sample")


def extract_voc():
    """Keep the VOC 2012 official segmentation train images and masks."""
    import tarfile
    archive_path = os.path.join(RAW, "archives", "VOCtrainval_11-May-2012.tar")
    if not os.path.isfile(archive_path):
        raise SystemExit("missing %s" % archive_path)
    dest = os.path.join(RAW, "voc")
    os.makedirs(dest, exist_ok=True)
    train_name = "VOCdevkit/VOC2012/ImageSets/Segmentation/train.txt"
    with tarfile.open(archive_path, "r:") as tar:
        member = tar.getmember(train_name)
        tar.extract(member, dest)
    with open(os.path.join(dest, train_name)) as handle:
        image_ids = set(line.strip() for line in handle if line.strip())
    png_prefix = "VOCdevkit/VOC2012/SegmentationClass/"
    jpg_prefix = "VOCdevkit/VOC2012/JPEGImages/"
    got_png = 0
    got_jpg = 0
    with tarfile.open(archive_path, "r:") as tar:
        for member in tar:
            name = member.name
            if name.startswith(png_prefix) and name.endswith(".png"):
                image_id = os.path.splitext(os.path.basename(name))[0]
                if image_id in image_ids:
                    tar.extract(member, dest)
                    got_png += 1
            elif name.startswith(jpg_prefix) and name.endswith(".jpg"):
                image_id = os.path.splitext(os.path.basename(name))[0]
                if image_id in image_ids:
                    tar.extract(member, dest)
                    got_jpg += 1
    if got_png != len(image_ids) or got_jpg != len(image_ids):
        raise SystemExit("VOC extract png=%d jpg=%d ids=%d" % (got_png, got_jpg, len(image_ids)))
    print("extracted voc segmentation train (%d)" % len(image_ids))


def build_kvasir():
    root = os.path.join(RAW, "kvasir")
    image_root = find_named_dir(root, "images")
    mask_root = find_named_dir(root, "masks")
    masks = index_by_stem(mask_root)
    records = []
    for dirpath, _dirs, files in os.walk(image_root):
        for filename in files:
            if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            stem = os.path.splitext(filename)[0]
            mask = masks.get(stem)
            if mask is None:
                continue
            records.append(record(stem, os.path.join(dirpath, filename), mask, 1, "polyp"))
    if len(records) < N_TOTAL:
        raise SystemExit("Kvasir-SEG has %d pairs, need 500" % len(records))
    rng = random.Random(SEED)
    rng.shuffle(records)
    chosen = records[:N_TOTAL]
    rng.shuffle(chosen)
    for index, row in enumerate(chosen):
        row["split"] = "test" if index < N_TEST else "train"
        row["note"] = "constant retrieval label polyp"
    return chosen


def write_merged_mask(part_paths, image_key, dest):
    from src.data.pngutil import read_indices
    width = height = None
    canvas = None
    for class_id, part_name in enumerate(CELEBA_PARTS, start=1):
        path = part_paths.get((image_key, part_name))
        if path is None:
            continue
        part_w, part_h, values = read_indices(path)
        if canvas is None:
            width, height = part_w, part_h
            canvas = bytearray(width * height)
        elif (part_w, part_h) != (width, height):
            raise SystemExit("CelebAMask part size changed for image %d" % image_key)
        for index, value in enumerate(values):
            if value > 0:
                canvas[index] = class_id
    if canvas is None:
        raise SystemExit("no part masks for CelebAMask image %d" % image_key)
    write_gray_png(dest, width, height, canvas)


def find_attribute_file(root):
    hits = []
    for dirpath, _dirs, files in os.walk(root):
        for filename in files:
            lower = filename.lower()
            if "attr" in lower and lower.endswith(".txt"):
                hits.append(os.path.join(dirpath, filename))
    if not hits:
        raise SystemExit("CelebAMask attribute file with a Male column was not in the download")
    hits.sort(key=lambda path: (0 if "mask" in os.path.basename(path).lower() else 1, path))
    return hits[0]


def read_male_column(path):
    with open(path, newline="") as handle:
        rows = list(csv.reader(handle, delimiter=" ", skipinitialspace=True))
    header_index = None
    male_col = None
    for index, row in enumerate(rows):
        cells = [cell for cell in row if cell]
        if "Male" in cells:
            header_index = index
            male_col = cells.index("Male")
            break
    if male_col is None:
        raise SystemExit("Male column not found in %s" % path)
    male = {}
    for row in rows[header_index + 1:]:
        cells = [cell for cell in row if cell]
        if len(cells) <= male_col:
            continue
        name = os.path.splitext(os.path.basename(cells[0]))[0]
        if not name.isdigit():
            continue
        male[int(name)] = int(cells[male_col])
    if not male:
        raise SystemExit("no Male labels parsed from %s" % path)
    return male


def npy_bitmap_meta(path):
    with open(path, "rb") as handle:
        magic = handle.read(6)
        if magic != b"\x93NUMPY":
            raise SystemExit("not an npy file: %s" % path)
        major = handle.read(1)[0]
        handle.read(1)
        if major == 1:
            header_len = struct.unpack("<H", handle.read(2))[0]
        else:
            header_len = struct.unpack("<I", handle.read(4))[0]
        header = ast.literal_eval(handle.read(header_len).decode("latin1").strip())
        offset = handle.tell()
    shape = header["shape"]
    if len(shape) != 2 or shape[1] != 784:
        raise SystemExit("expected (N, 784) bitmap, found %s" % (shape,))
    return offset, shape[0]


def list_images(folder):
    found = []
    if not os.path.isdir(folder):
        return found
    for dirpath, _dirs, files in os.walk(folder):
        for filename in files:
            if filename.endswith(IMAGE_EXTS) or filename.lower().endswith((".jpg", ".jpeg", ".png")):
                found.append(os.path.join(dirpath, filename))
    return found


def find_images_root(root):
    for dirpath, dirs, _files in os.walk(root):
        if os.path.basename(dirpath) == "images" and dirs:
            return dirpath
    raise SystemExit("no images directory under %s" % root)


def find_class_root(root, class_names):
    wanted = set(class_names)
    for dirpath, dirs, _files in os.walk(root):
        if wanted <= set(dirs):
            return dirpath
    raise SystemExit("class folders %s not found under %s" % (class_names[0], root))


def find_named_dir(root, name):
    for dirpath, dirs, _files in os.walk(root):
        if os.path.basename(dirpath) == name:
            return dirpath
        if name in dirs:
            return os.path.join(dirpath, name)
    raise SystemExit("directory %s not found under %s" % (name, root))


def first_dir(root, name):
    direct = os.path.join(root, name)
    if os.path.isdir(direct):
        return direct
    return find_named_dir(root, name)


def index_by_stem(root):
    found = {}
    for dirpath, _dirs, files in os.walk(root):
        for filename in files:
            stem, ext = os.path.splitext(filename)
            if ext.lower() in (".jpg", ".jpeg", ".png"):
                found[stem] = os.path.join(dirpath, filename)
    return found


def self_check():
    classes = ["c%d" % index for index in range(10)]
    by_name = {name: [{"id": "%s-%d" % (name, item)} for item in range(80)] for name in classes}
    labels = {name: index for index, name in enumerate(classes)}
    rows = assign(by_name, {name: 50 for name in classes}, {name: 10 for name in classes}, labels, SEED)
    assert len(rows) == 500
    assert sum(1 for row in rows if row["split"] == "train") == 400
    assert sum(1 for row in rows if row["split"] == "test") == 100

    food_names = ["f%03d" % index for index in range(101)]
    n_images, n_test, train_only = food_plan(food_names, SEED)
    assert sorted(n_images.values()).count(5) == 96
    assert sorted(n_images.values()).count(4) == 5
    assert n_test[train_only] == 0
    assert sum(n_test.values()) == 100
    assert sum(n_images[name] - n_test[name] for name in food_names) == 400

    pet_names = ["b%02d" % index for index in range(37)]
    n_images, n_test = pets_plan(pet_names, SEED)
    assert sum(n_images.values()) == 500
    assert sum(n_test.values()) == 100
    assert all(n_test[name] >= 1 and n_images[name] - n_test[name] >= 1 for name in pet_names)

    by_class = {class_id: [{"image_id": "%d-%d" % (class_id, item)} for item in range(30)] for class_id in range(1, 21)}
    voc_rows = voc_select(by_class, SEED)
    assert len(voc_rows) == 500
    for split in ("train", "test"):
        present = set(row["label"] for row in voc_rows if row["split"] == split)
        assert present == set(range(1, 21))

    celeba_rows = []
    for index in range(800):
        parts = {0, 1}
        if index % 17 == 0:
            parts.add(14)
        celeba_rows.append({"image_id": str(index), "parts": parts, "label": index % 2, "label_name": "male", "path": "x", "mask_path": "y"})
    for part in range(0, 19):
        celeba_rows[part]["parts"] = {0, part}
        celeba_rows[100 + part]["parts"] = {0, part}
    selected = celeba_select(celeba_rows, SEED)
    assert len(selected) == 500
    assert sum(1 for row in selected if row["split"] == "train") == 400
    assert sum(1 for row in selected if row["split"] == "test") == 100

    pool = [record(str(index), "img", "mask", 1, "polyp") for index in range(1000)]
    rng = random.Random(SEED)
    rng.shuffle(pool)
    chosen = pool[:500]
    assert len(chosen) == 500

    pixels = bytes([index % 256 for index in range(16)])
    path = os.path.join(MANIFESTS, "_png_self_check.png")
    os.makedirs(MANIFESTS, exist_ok=True)
    write_gray_png(path, 4, 4, pixels)
    counts = histogram(path)
    os.remove(path)
    assert sum(counts.values()) == 16
    print("self-check ok")


BUILDERS = {
    "imagenette": build_imagenette,
    "food101": build_food,
    "eurosat": build_eurosat,
    "quickdraw": build_quickdraw,
    "pets": build_pets,
    "voc": build_voc,
    "celebamask": build_celeba,
    "kvasir": build_kvasir,
}


if __name__ == "__main__":
    sys.exit(main(sys.argv) or 0)
