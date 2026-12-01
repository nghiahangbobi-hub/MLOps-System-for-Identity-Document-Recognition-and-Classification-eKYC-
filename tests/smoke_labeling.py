"""Prepare an isolated labeling fixture and verify the packaged HTTP flow."""

import argparse
import base64
import csv
import json
from pathlib import Path
from urllib.request import Request, urlopen


IMAGE_ID = "smoke/esp_id/1"
IMAGE_PATH = "fixture.png"
IMAGE = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+j1McAAAAASUVORK5CYII="
)


def prepare(dataset):
    root = dataset / "MIDV2020_sample_5GB"
    root.mkdir(parents=True)
    (root / IMAGE_PATH).write_bytes(IMAGE)
    with (root / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id", "image_path", "template_id", "document_id", "split", "label", "quality_status"))
        writer.writerow((IMAGE_ID, IMAGE_PATH, "esp_id", "esp_id/1", "train", "ID_Card", ""))


def check(base_url, export):
    def request(action, data):
        url = f"{base_url}/api/label/{action}"
        headers = {"Content-Type": "application/json", "X-EKYC-Label": "1"}
        with urlopen(Request(url, json.dumps(data).encode(), headers), timeout=30) as response:
            return response.read()

    with urlopen(base_url + "/label", timeout=15) as response:
        assert b"/assets/label.js" in response.read()
    project = json.loads(request("project", {}))["url"]
    assert project.endswith("/data") and "/projects/" in project
    assert any(batch["id"] == "initial" for batch in json.loads(request("batches", {})))
    batch = {"batch": "initial"}
    task = dict(batch, image_id=IMAGE_ID)
    assert json.loads(request("tasks", batch)) == [{"id": IMAGE_ID, "reviewed": False}]
    assert request("image", task) == IMAGE
    label = dict(task, label="ID_Card", quality="Glare")
    assert json.loads(request("save", label))["saved"]
    assert json.loads(request("save", label))["saved"]
    assert json.loads(request("tasks", batch)) == [{"id": IMAGE_ID, "reviewed": True}]
    assert json.loads(request("project", {}))["url"] == project
    raw_export = request("export", batch)
    exported, = json.loads(raw_export)
    assert exported["data"]["image_path"] == IMAGE_PATH
    annotation, = [entry for entry in exported["annotations"] if not entry.get("was_cancelled")]
    assert {result["from_name"]: result["value"]["choices"] for result in annotation["result"]} == {
        "document_type": ["ID_Card"], "quality": ["Glare"],
    }
    if export is not None:
        export.write_bytes(raw_export)
    print("Label Studio account, task generation, image, save and export passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare").add_argument("dataset", type=Path)
    check_parser = commands.add_parser("check")
    check_parser.add_argument("base_url")
    check_parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.dataset)
    else:
        check(args.base_url, args.export)
