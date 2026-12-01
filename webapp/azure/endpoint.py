"""Roll out a completed eKYC job to a stable Azure ML endpoint."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from azure.stage import stage
from modeling.scoring_client import parse_prediction
from .setup import AzureSetup


MODEL = "ekyc-document-classifier"
DEPLOYMENT = "blue"
SAMPLE = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+j1McAAAAASUVORK5CYII="


def rollout(setup, scope, job, endpoint, sku):
    from modeling.workflow import check_release

    if not re.fullmatch(r"[a-z][a-z0-9-]{1,30}[a-z0-9]", endpoint):
        raise ValueError("Tên endpoint Azure phải có từ 3 đến 32 ký tự hợp lệ.")
    if not re.fullmatch(r"Standard_[A-Za-z0-9_]+", sku):
        raise ValueError("Hãy cấu hình SKU máy ảo của endpoint Azure.")
    if setup.command("ml", "job", "show", *scope, "--name", job)["status"] != "Completed":
        raise ValueError("Chỉ triển khai job Azure đã hoàn tất.")

    with TemporaryDirectory(prefix="ekyc-endpoint-") as directory:
        root = Path(directory)
        evidence = root / "evidence"
        setup.command("ml", "job", "download", *scope, "--name", job, "--output-name", "evidence",
                      "--download-path", str(evidence), timeout=180)
        reports = list(evidence.rglob("workflow.json"))
        if len(reports) != 1:
            raise ValueError("Job thiếu báo cáo nghiệm thu duy nhất trong output evidence.")
        bundle = check_release(reports[0].parent)
        metadata = json.loads((bundle / "metadata.json").read_text(encoding="utf-8"))
        threshold = metadata["confidence_threshold"]
        quality = metadata["has_quality_head"]

        spec = root / "aml"
        stage(spec, training_only=False)
        versions = setup.command("ml", "model", "list", *scope, "--name", MODEL,
                                 "--query", "[].{version:version,job:tags.training_job}")
        version = next((item["version"] for item in versions if item["job"] == job), None)
        if version is None:
            version = setup.command("ml", "model", "create", *scope, "--name", MODEL,
                                    "--type", "custom_model", "--path", str(bundle),
                                    "--tags", f"training_job={job}", "--query", "version", timeout=300)
        model = f"azureml:{MODEL}:{version}"
        environments = setup.command("ml", "environment", "list", *scope, "--name", "ekyc-inference",
                                     "--query", "[].version")
        if "1" not in environments:
            setup.command("ml", "environment", "create", *scope, "--file",
                          str(spec / "environment-inference.yml"), timeout=300, output=False)

        names = setup.command("ml", "online-endpoint", "list", *scope, "--query", "[].name")
        if endpoint not in names:
            setup.command("ml", "online-endpoint", "create", *scope, "--file", str(spec / "endpoint.yml"),
                          "--name", endpoint, timeout=900, output=False)
        current = setup.command("ml", "online-endpoint", "show", *scope, "--name", endpoint)
        traffic = {name: percent for name, percent in (current.get("traffic") or {}).items() if percent}
        if traffic not in ({}, {DEPLOYMENT: 100}) or any((current.get("mirror_traffic") or {}).values()):
            raise ValueError("Endpoint có quy tắc lưu lượng riêng. Kiểm tra trước khi tự cập nhật.")
        uri = current.get("scoring_uri", "")
        if current.get("auth_mode") != "key" or urlsplit(uri).scheme != "https":
            raise ValueError("Endpoint cần URL HTTPS và xác thực bằng khóa.")
        key = setup.command("ml", "online-endpoint", "get-credentials", *scope, "--name", endpoint,
                            "--query", "primaryKey")
        if not isinstance(key, str) or not key:
            raise ValueError("Không lấy được khóa gọi Azure Endpoint.")

        deployments = setup.command("ml", "online-deployment", "list", *scope, "--endpoint-name", endpoint)
        deployed = next((item for item in deployments if item["name"] == DEPLOYMENT), None)
        deployed_version = None
        if deployed:
            reference = deployed.get("model") or ""
            match = re.search(rf"(?:^azureml:{MODEL}:|/models/{MODEL}/versions/)([0-9]+)$", reference)
            if not match:
                raise ValueError("Deployment đã được dùng cho model khác. Hãy kiểm tra cấu hình Azure.")
            deployed_version = match[1]
        previous = f"azureml:{MODEL}:{deployed_version}" if traffic and deployed_version else None

        def deploy(action, reference):
            setup.command("ml", "online-deployment", action, *scope, "--endpoint-name", endpoint,
                          "--name", DEPLOYMENT, "--file", str(spec / "deployment.yml"),
                          "--set", f"name={DEPLOYMENT}", f"endpoint_name={endpoint}", f"model={reference}",
                          f"instance_type={sku}", timeout=1800, output=False)

        sample = root / "sample.json"
        sample.write_text(json.dumps({"image_base64": SAMPLE}), encoding="utf-8")
        invoke = ("ml", "online-endpoint", "invoke", *scope, "--name", endpoint, "--request-file", str(sample))
        changed = not (deployed and deployed.get("provisioning_state") == "Succeeded"
                       and deployed_version == str(version))
        try:
            if changed:
                deploy("update" if deployed else "create", model)
            if not traffic:
                parse_prediction(setup.command(*invoke, "--deployment-name", DEPLOYMENT, timeout=60))
                setup.command("ml", "online-endpoint", "update", *scope, "--name", endpoint,
                              "--traffic", f"{DEPLOYMENT}=100", timeout=300, output=False)
            parse_prediction(setup.command(*invoke, timeout=60))
        except (KeyError, RuntimeError, TypeError, ValueError):
            if changed and previous and previous != model:
                deploy("update", previous)
                parse_prediction(setup.command(*invoke, timeout=60))
            raise
        return {"name": endpoint, "deployment": DEPLOYMENT, "model": model, "url": uri,
                "threshold": threshold, "quality": quality}, key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--instance-type", required=True)
    args = parser.parse_args()
    try:
        cli = shutil.which(os.getenv("EKYC_AZ_CLI", "az"))
        if cli is None:
            raise ValueError("Hãy chạy lệnh trong gói Docker có Azure CLI.")
        setup = AzureSetup(cli, Path("runs"))
        workspace = setup.selected_workspace()
        if not workspace:
            raise ValueError("Hãy chọn Resource Group và workspace trên webapp trước.")
        release, _ = rollout(setup, setup.scope(workspace), args.job, args.endpoint, args.instance_type)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(release))


if __name__ == "__main__":
    main()
