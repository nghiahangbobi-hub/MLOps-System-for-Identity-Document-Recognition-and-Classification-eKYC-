"""HTTP endpoints for Azure setup and training submission."""

import logging
import subprocess

from . import submit, workspace
from ..prediction.models import activate_bundle, model_status

LOGGER = logging.getLogger("ekyc.webapp")


def submit_inputs(request, _route):
    inputs = submit.inputs()
    request.reply_json(200, {"inputs": inputs, "revision": submit.revision(inputs) if inputs else None})


def azure_setup(request, action):
    data = request.operator_json("X-EKYC-Azure-Setup")
    if data is None:
        return
    setup = request.server.azure_setup
    if setup is None:
        if action == "status":
            request.reply(200, b'{"result":{"state":"unavailable"}}')
            return
        message = "Hãy khởi động ứng dụng với compose.azure.yaml để bật Azure CLI."
        request.reply_json(503, {"error": message})
        return
    try:
        if action == "login":
            result = setup.start_login()
        elif action == "logout":
            result = setup.logout()
        elif action == "status":
            result = setup.login_status()
        elif action == "boot":
            result = request.server.azure_boot.snapshot()
        elif setup.login_status()["state"] != "connected":
            raise ValueError("Hãy đăng nhập Azure trước.")
        elif action == "select-workspace":
            result = setup.select_workspace(data)
        elif action == "catalog":
            result = setup.catalog()
        elif action == "locations":
            result = setup.locations(data)
        elif action == "groups":
            result = setup.resource_groups(data)
        elif action == "group-inventory":
            result = workspace.inventory(setup, data)
        elif action == "completed-jobs":
            result = setup.completed_jobs(setup.scope(data))
        elif action in {"create", "delete-group", "configure-boot", "reuse-job"}:
            if not setup.operation_lock.acquire(blocking=False):
                request.reply(409, b'{"error":"An Azure setup operation is already running."}')
                return
            try:
                if action == "create":
                    result = setup.create_workspace(data)
                elif action == "delete-group":
                    result = workspace.delete(setup, data, lambda subscription, group: detach_azure_group(
                        request.server, subscription, group))
                    setup.forget_group(setup.subscription(data), result["group"])
                elif action == "reuse-job":
                    scope = setup.scope(data)
                    job = setup.name(data, "job")
                    info = setup.command("ml", "job", "show", *scope, "--name", job)
                    if info.get("status") != "Completed" or "model_bundle" not in (info.get("outputs") or {}):
                        raise ValueError("Hãy chọn job đã hoàn tất có output model_bundle.")
                    setup.load_job_bundle(scope, job, lambda bundle: activate_bundle(
                        request.server, bundle, source="azure", name=job))
                    result = model_status(request.server)
                else:
                    request.server.azure_boot.configure(data)
                    setup.select_workspace(data)
                    result = request.server.azure_boot.snapshot()
            finally:
                setup.operation_lock.release()
        else:
            request.reply(404, b'{"error":"Unknown Azure setup action."}')
            return
        request.reply_json(200, {"result": result})
    except (KeyError, TypeError, ValueError) as exc:
        request.reply_json(400, {"error": str(exc)})
    except (ImportError, OSError, RuntimeError):
        LOGGER.exception("Azure setup failed")
        request.reply_json(502, {"error": "Thiết lập Azure chưa thành công. Kiểm tra quyền, quota hoặc bundle."})


def detach_azure_group(server, subscription, group):
    job = server.azure_boot.job
    if server.azure_boot.detach_group(subscription, group):
        with server.model_lock:
            active = server.active_model
            if active and active["source"] == "azure" and active["name"] == job:
                server.local_score = server.active_model = None
                if server.monitoring_threshold is None:
                    server.monitoring.threshold = 0.7


def submit_azure(request):
    if not request.local_operator_request("X-EKYC-Azure-Approval"):
        return
    config = submit.inputs()
    if config is None:
        request.reply_json(409, {"error": "Cần cấu hình compute và data asset đã duyệt."})
        return
    if request.headers.get("X-EKYC-Azure-Inputs") != submit.revision(config):
        request.reply_json(409, {"error": "Cấu hình đã thay đổi. Hãy tải lại trang trước khi phê duyệt."})
        return
    try:
        result = submit.submit(config)
    except RuntimeError as exc:
        request.reply_json(502, {"error": str(exc)})
    except (OSError, subprocess.SubprocessError):
        request.reply_json(502, {"error": "Không gửi được yêu cầu Azure. Kiểm tra Azure CLI."})
    else:
        request.reply_json(200 if result["existing"] else 202, result)
