#!/bin/bash
# Download raw datasets one at a time.
# A finished manifest is left alone. Archives are deleted after a successful
# extract so the scratch quota is not held by both copies.
# Food-101, EuroSAT, VOC, and CelebAMask keep a seed-42 sample, not the full tree.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ARCH="$ROOT/data/raw/archives"
mkdir -p "$ARCH" "$ROOT/data/raw/quickdraw" "$ROOT/logs"
cd "$ROOT"

fetch() {
  local url="$1" dest="$2"
  shift 2
  if [[ -f "$dest" ]]; then
    echo "have $dest"
    return 0
  fi
  echo "GET $dest"
  curl -L -C - --fail --retry 5 --retry-delay 2 "$@" -o "$dest" "$url"
}

skip_if_manifest() {
  local name="$1"
  if [[ -f "$ROOT/data/manifests/${name}.csv" ]]; then
    echo "SKIP $name (manifest exists)"
    return 0
  fi
  return 1
}

job_imagenette() {
  skip_if_manifest imagenette && return 0
  local dest="$ARCH/imagenette2-320.tgz"
  fetch "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz" "$dest"
  mkdir -p "$ROOT/data/raw/imagenette"
  tar --exclude='._*' -xf "$dest" -C "$ROOT/data/raw/imagenette"
  rm -f "$dest"
}

job_food() {
  skip_if_manifest food101 && return 0
  local dest="$ARCH/food-101.tgz"
  fetch "https://s3.amazonaws.com/fast-ai-imageclas/food-101.tgz" "$dest"
  /usr/bin/python3 -m src.data.manifest extract-food
  rm -f "$dest"
}

job_eurosat() {
  skip_if_manifest eurosat && return 0
  local dest="$ARCH/EuroSAT_RGB.zip"
  fetch "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1" "$dest"
  /usr/bin/python3 -m src.data.manifest extract-eurosat
  rm -f "$dest"
}

job_pets() {
  skip_if_manifest pets && return 0
  local images="$ARCH/pets_images.tar.gz"
  local ann="$ARCH/pets_annotations.tar.gz"
  fetch "https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz" "$images"
  fetch "https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz" "$ann"
  mkdir -p "$ROOT/data/raw/pets"
  tar --exclude='._*' -xzf "$images" -C "$ROOT/data/raw/pets"
  rm -f "$images"
  tar --exclude='._*' -xzf "$ann" -C "$ROOT/data/raw/pets"
  rm -f "$ann"
}

job_voc() {
  skip_if_manifest voc && return 0
  local dest="$ARCH/VOCtrainval_11-May-2012.tar"
  fetch "http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar" "$dest"
  /usr/bin/python3 -m src.data.manifest extract-voc
  rm -f "$dest"
}

job_kvasir() {
  skip_if_manifest kvasir && return 0
  local dest="$ARCH/kvasir-seg.zip"
  fetch "https://datasets.simula.no/downloads/kvasir-seg.zip" "$dest" -k
  mkdir -p "$ROOT/data/raw/kvasir"
  unzip -q -o "$dest" -d "$ROOT/data/raw/kvasir"
  rm -f "$dest"
}

job_celeba() {
  skip_if_manifest celebamask && return 0
  local dest="$ARCH/CelebAMask-HQ.zip"
  fetch "https://huggingface.co/datasets/RichardErkhov/celebamask-hq/resolve/main/CelebAMask-HQ.zip" "$dest"
  /usr/bin/python3 -m src.data.manifest extract-celeba
  rm -f "$dest"
}

job_quickdraw() {
  skip_if_manifest quickdraw && return 0
  local name
  for name in airplane apple bicycle bird car cat dog fish flower house; do
    fetch "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/${name}.npy" \
      "$ROOT/data/raw/quickdraw/${name}.npy"
  done
}

fail=0
for name in imagenette food eurosat pets voc kvasir celeba quickdraw; do
  echo "START $name"
  if "job_$name"; then
    echo "OK $name"
  else
    echo "FAIL $name"
    fail=1
  fi
done
exit "$fail"
