"""Validate and publish reviewed datasets before submitting Azure training."""

from collections import Counter
from base64 import b64encode
from hashlib import md5, sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.parse import unquote

from data_pipeline.manifest import QUALITY_LABELS, read_manifest, write_manifest
from data_pipeline.stage import materialize
from labeling.hitl import completed_corrections
from labeling.label_studio import apply_reviews
from ..azure.resources import available_compute
from .projects import BATCHES, RETRAIN_BATCHES


DATASET = "azureml:ekyc-midv-frames:assignment13-v1"
BASE_MANIFEST = "azureml:ekyc-midv-manifest:assignment13-v1"
ASSET = "ekyc-midv-manifest"
MIDV_VERSION = re.compile(r"midv5gb-([0-9a-f]{16})")


def enqueue(setup, boot, page, batch):
    if not isinstance(batch, str) or batch not in BATCHES:
        raise ValueError("Chọn một lô gán nhãn hợp lệ.")
    if setup is None or setup.login_status()["state"] != "connected":
        raise ValueError("Hãy đăng nhập qua Kết nối Azure trước.")
    initial = batch not in RETRAIN_BATCHES
    reviewed = page.initial_reviews(require_complete=True) if initial else list(page.tasks(batch).values())

    def prepare():
        if not setup.operation_lock.acquire(blocking=False):
            raise ValueError("Một thao tác Azure khác đang chạy. Hãy thử lại.")
        try:
            if initial:
                publish_initial(setup, boot, page.dataset, reviewed)
            else:
                publish(setup, boot, page.dataset, reviewed, batch)
        finally:
            setup.operation_lock.release()

    return boot.publish_reviewed(prepare)


def prepare_manifest(base, tasks, directory):
    export, manifest = directory / "reviews.json", directory / "manifest.csv"
    export.write_text(json.dumps(tasks, ensure_ascii=False), encoding="utf-8")
    apply_reviews(base, export, manifest)
    rows = read_manifest(manifest)
    support = Counter(("validation" if row["split"] == "val" else row["split"], row["quality_status"])
                      for row in rows if row.get("quality_source", "").strip().lower() == "reviewed")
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


def asset_blob(setup, config, reference, kind):
    scope = setup.scope(config)
    _, name, version = reference.split(":")
    asset = setup.command("ml", "data", "show", *scope, "--name", name, "--version", version)
    match = re.search(r"/datastores/([^/]+)/paths/(.+)$", asset["path"])
    if asset["type"] != kind or not asset["path"].startswith("azureml://") or not match:
        raise ValueError("Asset eKYC cần trỏ đến dữ liệu có phiên bản trong Azure Blob.")
    datastore, path = match.groups()
    storage = setup.command("ml", "datastore", "show", *scope, "--name", datastore)
    return (("--account-name", storage["account_name"], "--container-name", storage["container_name"],
             "--subscription", config["subscription"], "--auth-mode", "login"), unquote(path))


def merge_intake_labels(rows, candidates):
    """Correct reviewed train rows; never move held-out images into training."""
    indexed = {(row.get("sha256") or "").lower(): row for row in rows}
    additions = []
    changed = False
    for digest, (image, label, quality) in sorted(candidates.items()):
        row = indexed.get(digest)
        if row is None:
            additions.append((digest, image, label, quality))
            continue
        if row["split"] != "train":
            raise ValueError("Ảnh thuộc validation/test chỉ dùng đánh giá, không được dùng để huấn luyện lại.")
        if (row["label"], row.get("quality_status"), row.get("quality_source")) != (label, quality, "reviewed"):
            row.update(label=label, quality_status=quality, quality_source="reviewed")
            changed = True
    return additions, changed


def publish_intake(setup, boot, config, candidates):
    with TemporaryDirectory(prefix="ekyc-review-intake-") as directory:
        directory = Path(directory)
        base = directory / "base.csv"
        source, name = asset_blob(setup, config, config["manifest"], "uri_file")
        setup.command("storage", "blob", "download", *source, "--name", name, "--file", str(base),
                      "--no-progress", timeout=180, output=False)
        rows = read_manifest(base, preserve_extra=True)
        digests = {(row.get("sha256") or "").lower() for row in rows}
        if not digests or any(not re.fullmatch(r"[0-9a-f]{64}", digest) for digest in digests):
            raise ValueError("Manifest gốc cần SHA-256 cho từng ảnh để tránh thêm lại ảnh validation/test.")
        additions, changed = merge_intake_labels(rows, candidates)
        if not additions and not changed:
            return

        storage, prefix = asset_blob(setup, config, config["source"], "uri_folder")
        boot.publication_step("Đang tải ảnh đã gán nhãn lên Azure Blob.")
        for digest, image, label, quality in additions:
            contents = image.read_bytes()
            if sha256(contents).hexdigest() != digest:
                raise ValueError("Nội dung ảnh chờ duyệt đã thay đổi.")
            relative = f"review-intake/{image.name}"
            blob = f"{prefix.rstrip('/')}/{relative}"
            checksum = b64encode(md5(contents, usedforsecurity=False).digest()).decode("ascii")
            try:
                setup.command("storage", "blob", "upload", *storage, "--name", blob, "--file", str(image),
                              "--overwrite", "false", "--content-md5", checksum, "--no-progress",
                              timeout=180, output=False)
            except RuntimeError:
                stored = setup.command("storage", "blob", "show", *storage, "--name", blob,
                                       "--query", "properties.contentSettings.contentMd5")
                if stored != checksum:
                    raise ValueError("Ảnh trên Azure Blob không khớp bản đã duyệt.")
            identifier = f"review-intake/{digest}"
            rows.append({"image_id": identifier, "image_path": relative, "template_id": "review-intake",
                         "document_id": identifier, "split": "train", "label": label, "quality_status": quality,
                         "quality_source": "reviewed", "domain": "review-intake", "sha256": digest,
                         "size_bytes": str(len(contents))})

        manifest = directory / "manifest.csv"
        fields = list(dict.fromkeys(key for row in (rows[0], rows[-1]) for key in row))
        write_manifest(manifest, rows, fields=fields)
        read_manifest(manifest)
        version = "review-intake-" + sha256(manifest.read_bytes()).hexdigest()[:16]
        boot.publication_step("Đang đăng ký manifest và gửi job huấn luyện lại.")
        register(setup, setup.scope(config), ASSET, version, "uri_file", manifest)
        return boot.train_reviewed(dict(config, manifest=f"azureml:{ASSET}:{version}"))


def publish_initial(setup, boot, dataset, tasks):
    state = boot.snapshot(include_publication=False)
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


def publish(setup, boot, dataset, tasks, batch):
    state = boot.snapshot(include_publication=False)
    config = state["resources"]
    if not config or config["mode"] != "folder":
        raise ValueError("Hãy chọn bộ ảnh và manifest đã phê duyệt trước khi huấn luyện lại.")
    if not tasks or not all(any(completed_corrections(task.get("annotations", []))) for task in tasks):
        raise ValueError("Hãy xác nhận nhãn cho toàn bộ lô trước khi huấn luyện.")

    scope = setup.scope(config)
    with TemporaryDirectory(prefix="ekyc-reviewed-") as temporary:
        directory = Path(temporary)
        if batch == "glare":
            if config["source"] != DATASET or config["manifest"] != BASE_MANIFEST:
                raise ValueError("Lô ảnh lóa cũ cần dataset và manifest assignment13-v1.")
            base = dataset / "labeling" / "azure-assignment13-v1.csv"
            version_prefix = "assignment13-v2"
        else:
            source_version = config["source"].removeprefix("azureml:ekyc-midv-frames:")
            match = MIDV_VERSION.fullmatch(source_version)
            if not match or config["manifest"] != f"azureml:{ASSET}:{source_version}":
                raise ValueError("Lô ảnh lóa 5 GB cần dataset và manifest ban đầu cùng phiên bản.")
            if state["state"] != "ready":
                raise ValueError("Cần một job huấn luyện 5 GB đã hoàn tất để đọc manifest đã phê duyệt.")
            evidence = directory / "evidence"
            boot.publication_step("Đang tải manifest đã phê duyệt từ job Azure.")
            setup.command("ml", "job", "download", *scope, "--name", state["job"],
                          "--output-name", "evidence", "--download-path", str(evidence), timeout=180)
            candidates = [path for path in evidence.rglob("manifest.csv")
                          if sha256(path.read_bytes()).hexdigest()[:16] == match[1]]
            if len(candidates) != 1:
                raise ValueError("Không tìm thấy manifest khớp với phiên bản 5 GB đang dùng.")
            base = candidates[0]
            version_prefix = f"{source_version}-review"

        training_images = {row["image_id"]: row["image_path"] for row in read_manifest(base)
                           if row["split"] == "train"}
        if any(training_images.get(task["data"]["image_id"]) != task["data"]["image_path"] for task in tasks):
            raise ValueError("Lô ảnh không khớp ID và đường dẫn ảnh tập train trong manifest đang dùng.")
        manifest, missing = prepare_manifest(base, tasks, directory)
        if missing:
            raise ValueError("Manifest còn thiếu nhãn đã duyệt: " + ", ".join(missing))
        digest = sha256(manifest.read_bytes()).hexdigest()
        version = f"{version_prefix}-{digest[:16]}"
        reference = f"azureml:{ASSET}:{version}"
        boot.publication_step("Đang đăng ký manifest đã duyệt trên Azure.")
        register(setup, scope, ASSET, version, "uri_file", manifest)
    return boot.train_reviewed(dict(config, manifest=reference))
