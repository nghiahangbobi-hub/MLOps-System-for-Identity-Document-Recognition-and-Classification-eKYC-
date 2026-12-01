"""HTTP endpoints for metrics, training runs and logs."""

import logging
import sqlite3
import subprocess
from time import perf_counter, sleep
from urllib.error import HTTPError
from urllib.parse import parse_qs

from ..azure.jobs import LOG_SLOTS, azure_jobs, azure_log_command, stream_logs
from . import training
from .metrics import WINDOWS, azure_snapshot
from .runs import github_runs, local_build_log, local_builds, local_run_log, local_runs

LOGGER = logging.getLogger("ekyc.webapp")


def monitoring_snapshot(request, route):
    windows = parse_qs(route.query, keep_blank_values=True).get("window", ["1h"])
    if len(windows) != 1 or windows[0] not in WINDOWS:
        request.reply(400, b'{"error":"Unknown monitoring window."}')
        return
    if route.path.endswith("/live"):
        live_metrics(request, windows[0])
        return
    try:
        if route.path.endswith("/azure"):
            metrics = azure_snapshot(windows[0])
        else:
            metrics = metrics_snapshot(request, windows[0])
    except (OSError, sqlite3.Error, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        LOGGER.warning("Monitoring data unavailable for %s", route.path)
        request.reply(503, b'{"error":"Monitoring data unavailable."}')
        return
    request.reply_json(200, metrics)


def metrics_snapshot(request, window):
    metrics = request.server.monitoring.snapshot(
        window, request.server.review_queue, request.server.label_studio_url
    )
    review = getattr(request.server, "review", None)
    studio_url = request.server.label_studio_url.rstrip("/")
    metrics["label_studio_project_url"] = f"{studio_url}/projects/{review.project}/data" if review else None
    return metrics


def review_summary(request, _route):
    review = getattr(request.server, "review", None)
    summary = None
    if review is not None:
        try:
            summary = review.summary()
        except (OSError, ValueError, KeyError, TypeError, RuntimeError):
            request.reply(503, b'{"error":"Label Studio status unavailable."}')
            return
    request.reply_json(200, {"summary": summary})


def operation_list(request, route):
    source = route.path.rsplit("/", 1)[-1]
    load = {"azure": workspace_jobs, "github": github_runs, "builds": local_builds, "training": training_runs}[source]
    try:
        runs = load(request.server) if source == "azure" else load()
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError, KeyError, TypeError,
            training.TrainingUnavailable) as exc:
        message = "Không lấy được dữ liệu mới từ nguồn."
        if source == "azure":
            message = "Không đọc được Azure ML Jobs. Kiểm tra phiên Azure và quyền đọc workspace."
        elif source == "github" and isinstance(exc, HTTPError):
            if exc.headers.get("X-RateLimit-Remaining") == "0":
                message = "GitHub API đã hết lượt truy vấn. Chờ làm mới hạn mức hoặc cấu hình GH_TOKEN."
            elif exc.code in (401, 403, 404):
                message = "Kiểm tra tên repository và quyền đọc GitHub Actions của GH_TOKEN."
        LOGGER.warning("Could not load %s (%s)", load.__name__, type(exc).__name__)
        request.reply_json(503, {"error": message})
        return
    request.reply_json(200, {"runs": runs})


def workspace_connection(server):
    setup = server.azure_setup
    if setup is None or setup.login_status()["state"] != "connected":
        return None, None
    selected = setup.selected_workspace() or server.azure_boot.snapshot()["resources"]
    if selected is None:
        available = [
            {"subscription": sub["id"], "group": row["group"], "workspace": row["name"]}
            for sub in setup.catalog() for row in sub["workspaces"]
        ]
        if len(available) != 1:
            return None, None
        selected = setup.select_workspace(available[0])
    return ([setup.cli, "ml", "job"], [*setup.scope(selected), "--only-show-errors"]), setup.env


def workspace_jobs(server):
    command, env = workspace_connection(server)
    return azure_jobs(command, env=env)


def training_runs():
    training.reconcile()
    return local_runs(training.training_root())


def training_log(run_id):
    training.reconcile()
    return local_run_log(training.training_root(), run_id, "training.log")


def run_log(request, route):
    load = training_log if route.path.endswith("/training-log") else local_build_log
    names = parse_qs(route.query).get("run", [])
    try:
        if len(names) != 1:
            raise ValueError("Expected one run ID")
        result = load(names[0])
    except ValueError:
        request.reply(400, b'{"error":"Invalid run ID."}')
        return
    except (OSError, training.TrainingUnavailable):
        request.reply(404, b'{"error":"Log unavailable."}')
        return
    request.reply_json(200, result)


def live_metrics(request, window):
    request.start_events()
    previous = None
    until = perf_counter() + 90
    try:
        while perf_counter() < until:
            try:
                metrics = metrics_snapshot(request, window)
            except (sqlite3.Error, OSError):
                request.emit("unavailable", None)
                return
            if metrics != previous:
                request.emit("snapshot", metrics)
                previous = metrics
            else:
                request.emit("heartbeat", None)
            sleep(1)
    except OSError:
        pass


def operation_log(request, route):
    names = parse_qs(route.query).get("job", [])
    try:
        context, env = workspace_connection(request.server) if len(names) == 1 else (None, None)
        command = azure_log_command(names[0], context) if len(names) == 1 else None
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        command = None
    if command is None:
        request.reply(400, b'{"error":"Invalid job name or workspace configuration."}')
        return
    if not LOG_SLOTS.acquire(blocking=False):
        request.reply(429, b'{"error":"Too many open log streams."}')
        return
    try:
        request.start_events()
        try:
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL, env=env) as process:
                try:
                    message = stream_logs(process, request.emit)
                finally:
                    if process.poll() is None:
                        process.kill()
            request.emit("end", message)
        except (FileNotFoundError, subprocess.SubprocessError):
            request.emit("end", "Không đọc được luồng log Azure CLI.")
    except OSError:
        pass
    finally:
        LOG_SLOTS.release()


def start_training(request):
    if not request.local_operator_request("X-EKYC-Training"):
        return
    try:
        run = training.launch()
    except training.TrainingBusy as exc:
        code, result = 409, {"error": str(exc)}
    except training.TrainingUnavailable as exc:
        code, result = 503, {"error": str(exc)}
    except (OSError, ValueError) as exc:
        LOGGER.error("Could not start local training: %s", exc)
        code, result = 503, {"error": "Không thể khởi động huấn luyện. Kiểm tra thư mục runs/."}
    else:
        code, result = 202, {"run": run}
    request.reply_json(code, result)
