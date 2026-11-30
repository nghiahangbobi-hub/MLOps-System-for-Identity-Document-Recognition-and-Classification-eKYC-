"""Validate and publish reviewed datasets before submitting Azure training."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from data_pipeline.manifest import QUALITY_LABELS, read_manifest
from data_pipeline.stage import materialize
from labeling.hitl import completed_corrections
from labeling.label_studio import apply_reviews
from .resources import available_compute


DATASET = "azureml:ekyc-midv-frames:assignment13-v1"
BASE_MANIFEST = "azureml:ekyc-midv-manifest:assignment13-v1"
ASSET = "ekyc-midv-manifest"


def prepare_manifest(base, tasks, directory):
    export, manifest = directory / "reviews.json", directory / "manifest.csv"
    export.write_text(json.dumps(tasks, ensure_ascii=False), encoding="utf-8")
    apply_reviews(base, export, manifest)
    rows = read_manifest(manifest)
    support = Counter((row["split"], row["quality_status"]) for row in rows if row.get("quality_source") == "reviewed")
    missing = [f"{split}/{label}" for split in ("train", "validation", "test")
               for label in QUALITY_LABELS if not support[split, label]]
    return manifest, missing


def initial_coverage(dataset, tasks):
    base = dataset / "MIDV2020_sample_5GB" / "manifest.csv"
    with TemporaryDirectory(prefix="ekyc-coverage-") as temporary:
        _, missing = prepare_manifest(base, tasks, Path(temporary))
        return missing


def register(setup, scope, name, version, kind, path, timeout=120):
    try:
        setup.command("ml", "data", "create", *scope, "--name", name, "--version", version,
                      "--type", kind, "--path", str(path), timeout=timeout)
    except RuntimeError:
        setup.command("ml", "data", "show", *scope, "--name", name, "--version", version)


def publish_initial(setup, boot, dataset, tasks):
    state = boot.snapshot(include_publication=False)
    if state["state"] not in {"unconfigured", "failed", "ready"}:
        raise ValueError("Hãy đợi job hiện tại kết thúc trước khi gửi lượt mới.")
    selection = setup.selected_workspace() or state["resources"]
    if not selection:
        raise ValueError("Chọn Resource Group và workspace ở trang Kết nối Azure trước.")
    root = dataset / "MIDV2020_sample_5GB"
    with TemporaryDirectory(prefix="ekyc-initial-") as temporary:
        directory = Path(temporary)
        manifest, missing = prepare_manifest(root / "manifest.csv", tasks, directory)
        if missing:
            raise ValueError("Manifest ban đầu còn thiếu nhãn đã duyệt: " + ", ".join(missing))
        version = f"midv5gb-{sha256(manifest.read_bytes()).hexdigest()[:16]}"
        source = f"azureml:ekyc-midv-frames:{version}"
        reference = f"azureml:{ASSET}:{version}"
        if state["resources"] and state["resources"]["manifest"] == reference:
            raise ValueError("Manifest ban đầu này đã được gửi trong job hiện tại.")
        scope = setup.scope(selection)
        _, compute = available_compute(setup, scope)
        staged = directory / "dataset"
        boot.publication_step("Đang chuẩn bị ảnh được tham chiếu trong manifest.")
        materialize(root, manifest, staged)
        boot.publication_step("Đang tải bộ ảnh lên Azure. Job sẽ được gửi sau khi tải xong.")
        register(setup, scope, "ekyc-midv-frames", version, "uri_folder", staged, timeout=3600)
        boot.publication_step("Đang đăng ký phiên bản manifest trên Azure.")
        register(setup, scope, ASSET, version, "uri_file", manifest)
    boot.publication_step("Đã đăng ký dữ liệu. Đang chuẩn bị gửi job Azure.")
    return boot.train_reviewed(dict(selection, compute=compute, mode="folder", source=source, manifest=reference))


def publish(setup, boot, dataset, tasks):
    state = boot.snapshot(include_publication=False)
    config = state["resources"]
    if not config or config["source"] != DATASET or config["mode"] != "folder":
        raise ValueError("Lô này cần workspace đang cấu hình dataset assignment13-v1.")
    if state["state"] not in {"failed", "ready"}:
        raise ValueError("Hãy đợi job hiện tại kết thúc trước khi gửi lượt mới.")
    if not tasks or not all(any(completed_corrections(task.get("annotations", []))) for task in tasks):
        raise ValueError("Hãy xác nhận nhãn cho toàn bộ lô trước khi huấn luyện.")

    base = dataset / "labeling" / "azure-assignment13-v1.csv"
    training_ids = {row["image_id"] for row in read_manifest(base) if row["split"] == "train"}
    if any(task["data"]["image_id"] not in training_ids for task in tasks):
        raise ValueError("Lô này chỉ được cập nhật ảnh trong tập train.")
    with TemporaryDirectory(prefix="ekyc-reviewed-") as temporary:
        directory = Path(temporary)
        manifest, missing = prepare_manifest(base, tasks, directory)
        if missing:
            raise ValueError("Manifest còn thiếu nhãn đã duyệt: " + ", ".join(missing))
        digest = sha256(manifest.read_bytes()).hexdigest()
        version = f"assignment13-v2-{digest[:16]}"
        reference = f"azureml:{ASSET}:{version}"
        if config["manifest"] == reference:
            raise ValueError("Manifest của lô này đã được gửi trong job hiện tại.")
        if config["manifest"] != BASE_MANIFEST:
            raise ValueError("Manifest đang dùng đã đổi. Cần một lô duyệt dựa trên phiên bản hiện tại.")
        scope = setup.scope(config)
        boot.publication_step("Đang đăng ký manifest đã duyệt trên Azure.")
        register(setup, scope, ASSET, version, "uri_file", manifest)
    return boot.train_reviewed(dict(config, manifest=reference))
