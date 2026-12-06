"""Discover and activate bundles available to the local operator."""

from functools import partial
import json
import os
from pathlib import Path
import subprocess
import sys

from modeling.scoring_client import score


def available_bundles(runs):
    bundles = {}
    for source, root in (("archive", Path("models")), ("runs", runs)):
        root = root.resolve()
        for metadata in sorted(root.rglob("metadata.json")):
            folder = metadata.parent
            relative = folder.relative_to(root)
            weights = folder / "weights.pt"
            if (any(part.startswith(".") for part in relative.parts)
                    or not folder.resolve().is_relative_to(root)
                    or metadata.is_symlink() or weights.is_symlink()
                    or not metadata.is_file() or not weights.is_file()):
                continue
            bundles[f"{source}/{relative.as_posix()}"] = folder
    return bundles


def activate_bundle(server, bundle, *, source, name, bundle_id=None):
    from modeling import score as model_score

    with server.model_lock:
        metadata = model_score.load_bundle(bundle)
        if server.monitoring_threshold is None:
            server.monitoring.threshold = metadata["confidence_threshold"]
        server.local_score = model_score.run
        server.active_model = {"source": source, "name": name, "id": bundle_id,
                               "quality": metadata["has_quality_head"]}
        server.model_error = ""
    return metadata


def model_status(server):
    active = server.active_model
    if active is None and os.getenv("EKYC_SCORING_URL", "").strip():
        active = {"source": "endpoint", "name": os.getenv("AZ_ENDPOINT") or "Endpoint dự đoán"}
    return {"active": active, "error": server.model_error}


def receive_azure_bundle(server, bundle, *, name):
    if os.getenv("EKYC_AZURE_AUTO_ACTIVATE", "1") != "0":
        return activate_bundle(server, bundle, source="azure", name=name)
    # Loading uses a process-global predictor. Validate in a separate process
    # so a completed training job cannot replace the serving model implicitly.
    try:
        result = subprocess.run(
            [sys.executable, "-c", "import json,sys; from modeling.score import load_bundle; "
             "print(json.dumps(load_bundle(sys.argv[1])))", str(bundle)],
            capture_output=True, text=True, check=True, timeout=120)
        return json.loads(result.stdout)
    except (subprocess.SubprocessError, json.JSONDecodeError) as exc:
        raise ValueError("Không thể kiểm tra bundle của job Azure.") from exc


def activate_endpoint(server, release, key):
    with server.model_lock:
        if server.monitoring_threshold is None:
            server.monitoring.threshold = release["threshold"]
        server.local_score = partial(score, endpoint=(release["url"], key))
        server.active_model = {"source": "endpoint", "name": release["name"],
                               "id": release["model"], "quality": release["quality"]}
        server.model_error = ""
