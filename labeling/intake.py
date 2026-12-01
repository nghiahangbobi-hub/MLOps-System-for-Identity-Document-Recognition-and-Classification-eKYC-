"""Prepare a verified MIDV image for review without changing the training manifest."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from data_pipeline.images import MAX_IMAGE_BYTES, validate_jpeg
from data_pipeline.manifest import read_manifest, write_manifest
from data_pipeline.midv2020 import document_label
from data_pipeline.multisource import CAPTURE, DOMAINS
from data_pipeline.sample_midv import CLIP


def prepare(source_root, image, dataset_root, manifest, output):
    source_root = source_root.resolve(strict=True)
    source = (source_root / image).resolve(strict=True)
    domain, *parts = source.relative_to(source_root).parts
    pattern = CLIP if domain == "clips" else CAPTURE
    match = pattern.fullmatch("/".join(parts))
    if domain not in ("clips", *DOMAINS) or not match:
        raise ValueError("Use an image from the extracted MIDV-2020 mock dataset")
    template = match[1]
    document = f"{template}/{int(match[2])}"
    frame = f"/{int(match[3])}" if domain == "clips" else ""
    image_id = f"{domain}/{document}{frame}"
    rows = read_manifest(manifest, preserve_extra=True)
    label = document_label(template)
    if label is None or template == "rus_internalpassport":
        raise ValueError("The source template is outside the supported document classes")
    if any(row["template_id"] == template and row["split"] != "train" for row in rows):
        raise ValueError("Validation and test templates stay out of the review intake")
    if any(row["document_id"] == document or row.get("pending_review") for row in rows):
        raise ValueError("Use a new document instance and a published base manifest")

    validate_jpeg(source)
    with source.open("rb") as stream:
        data = stream.read(MAX_IMAGE_BYTES + 1)
    if not 0 < len(data) <= MAX_IMAGE_BYTES:
        raise ValueError("The image must fit the webapp's 8 MiB upload limit")
    digest = sha256(data).hexdigest()
    root = dataset_root.resolve(strict=True)
    for row in rows:
        path = (root / row["image_path"]).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError("A base image resolves outside the dataset")
        if path.stat().st_size == len(data) and sha256(path.read_bytes()).hexdigest() == digest:
            raise ValueError("The image bytes already exist in the dataset")

    relative = f"incoming/{digest}.jpg"
    incoming = root / relative
    row = dict(image_id=image_id, image_path=relative, template_id=template, document_id=document,
               split="train", label=label, quality_status="", quality_source="unreviewed",
               domain=domain, size_bytes=len(data), sha256=digest, pending_review="1",
               source_member="/".join(parts))
    fields = list(dict.fromkeys([*rows[0], *row]))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".intake-") as temporary:
        stage = Path(temporary) / "intake"
        stage.mkdir()
        write_manifest(stage / "pending.csv", [*rows, row], fields=fields)
        read_manifest(stage / "pending.csv")
        with (stage / "allowlist.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("image_id", "image_path"))
            writer.writerow((image_id, relative))
        if output.exists():
            raise FileExistsError(output)
        incoming.parent.mkdir(exist_ok=True)
        if incoming.parent.resolve() != incoming.parent:
            raise ValueError("Intake images must stay inside the dataset")
        try:
            with incoming.open("xb") as stream:
                stream.write(data)
        except FileExistsError:
            if incoming.is_symlink() or incoming.read_bytes() != data:
                raise
        stage.rename(output)
    return incoming


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-root", "image", "dataset-root", "manifest", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    try:
        print(prepare(**vars(parser.parse_args())))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
