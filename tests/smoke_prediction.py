"""Prepare a synthetic model bundle and verify packaged inference over HTTP."""

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen


def prepare(target):
    import torch
    from PIL import Image

    from modeling.network import ARCHITECTURE, DOCUMENT_LABELS, MEAN, QUALITY_LABELS, STD, build_model

    target.mkdir()
    torch.save(build_model(has_quality_head=True).state_dict(), target / "weights.pt")
    (target / "metadata.json").write_text(json.dumps({
        "format_version": 1,
        "architecture": ARCHITECTURE,
        "document_labels": DOCUMENT_LABELS,
        "quality_labels": QUALITY_LABELS,
        "has_quality_head": True,
        "confidence_threshold": 0.7,
        "preprocessing": {"image_size": 64, "mean": MEAN, "std": STD},
    }), encoding="utf-8")
    Image.new("RGB", (64, 64), "white").save(target / "input.png")


def check(base_url, image):
    for page in ("/", "/monitoring"):
        with urlopen(base_url + page, timeout=15) as response:
            assert response.status == 200

    request = Request(base_url + "/predict", image.read_bytes(), {"Content-Type": "image/png"})
    with urlopen(request, timeout=30) as response:
        result = json.load(response)
    assert result["label"] in {"ID_Card", "Passport"}
    assert result["status"] in {"Clear", "Blur", "Glare", "Occluded"}
    assert 0 <= result["confidence"] <= 1 and type(result["needs_review"]) is bool
    with urlopen(base_url + "/api/monitoring", timeout=15) as response:
        assert json.load(response)["scored"] == 1
    print("Packaged inference and monitoring passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare").add_argument("bundle", type=Path)
    check_parser = commands.add_parser("check")
    check_parser.add_argument("base_url")
    check_parser.add_argument("image", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.bundle)
    else:
        check(args.base_url, args.image)
