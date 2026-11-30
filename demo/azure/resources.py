"""Resolve the assets used by the project's Azure ML training workflow."""

import re

from .submit import ASSET


ASSET_ID = re.compile(r"/data/([A-Za-z0-9_-]+)/versions/([A-Za-z0-9_.-]+)/?$", re.IGNORECASE)


def versioned_reference(value):
    if isinstance(value, str):
        if ASSET.fullmatch(value):
            return value
        if match := ASSET_ID.search(value):
            return f"azureml:{match[1]}:{match[2]}"
    return None


def available_compute(setup, scope):
    computes = {
        row["name"] for row in setup.command("ml", "compute", "list", *scope)
        if row.get("type", "").lower() == "amlcompute" and row.get("provisioning_state") == "Succeeded"
    }
    if not computes:
        raise ValueError("Workspace chưa có Azure ML Compute cluster ở trạng thái sẵn sàng.")
    default_compute = "ekyc-cpu" if "ekyc-cpu" in computes else min(computes)
    return computes, default_compute


def resolve(setup, data):
    scope = setup.scope(data)
    config = dict(subscription=setup.subscription(data), group=setup.name(data, "group"),
                  workspace=setup.name(data, "workspace"))
    computes, default_compute = available_compute(setup, scope)
    for job_name in setup.completed_jobs(scope):
        job = setup.command("ml", "job", "show", *scope, "--name", job_name)
        if not {"model_bundle", "evidence"} <= (job.get("outputs") or {}).keys():
            continue
        inputs = job.get("inputs") or {}
        for mode, source, manifest in (("folder", "dataset", "manifest"), ("archive", "archive", "reviewed")):
            dataset_ref = versioned_reference(inputs.get(source, {}).get("path"))
            manifest_ref = versioned_reference(inputs.get(manifest, {}).get("path"))
            if dataset_ref and manifest_ref:
                preferred = (job.get("compute") or "").rsplit("/", 1)[-1].removeprefix("azureml:")
                return dict(config, mode=mode, compute=preferred if preferred in computes else default_compute,
                            source=dataset_ref, manifest=manifest_ref)

    assets = {row["name"]: row for row in setup.command("ml", "data", "list", *scope)}
    source = assets.get("ekyc-midv-frames", {})
    manifest = assets.get("ekyc-midv-manifest", {})
    version = source.get("latest_version")
    if (version and version == manifest.get("latest_version")
            and source.get("type") == "uri_folder" and manifest.get("type") == "uri_file"):
        return dict(config, mode="folder", compute=default_compute, source=f"azureml:ekyc-midv-frames:{version}",
                    manifest=f"azureml:ekyc-midv-manifest:{version}")
    raise ValueError("Workspace chưa có cặp dataset và manifest eKYC cùng phiên bản. Hãy đăng ký manifest đã duyệt.")
