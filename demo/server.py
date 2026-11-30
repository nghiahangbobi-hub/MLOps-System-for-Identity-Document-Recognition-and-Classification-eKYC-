"""Run from the repository root with python -m demo.server."""

import argparse
from base64 import b64decode, b64encode
from binascii import Error as Base64Error
from hmac import compare_digest
from hashlib import sha256
import json
import logging
import os
import shutil
import sqlite3
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from time import perf_counter, sleep
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

from demo import training
from demo.azure import submit as azure_submit
from demo.azure import reviewed_training
from demo.azure import workspace as azure_workspace
from demo.azure.boot import AzureBoot
from demo.azure.setup import AzureSetup
from demo.client import MAX_IMAGE_BYTES, ScoringError, encode_image, score
from demo.monitoring import Monitoring, WINDOWS, azure_snapshot
from demo.models import available_bundles
from demo.labeling_page import LabelingPage
from demo.operations import (
    LOG_SLOTS, azure_jobs, azure_log_command, github_runs, local_build_log, local_builds, local_run_log, local_runs, stream_logs,
)
from demo.review_queue import ReviewQueue

LOGGER = logging.getLogger("ekyc.demo")
UPLOAD_TIMEOUT_SECONDS = 15
PAGES = {"/": "index.html", "/monitoring": "monitoring.html", "/azure-setup": "azure_setup.html",
         "/models": "models.html", "/label": "label.html", "/review": "review.html"}


def render_page(path, *, review_enabled=False):
    root = Path(__file__).parent
    navigation = (root / "navigation.html").read_text(encoding="utf-8")
    label_link = '<a href="/review">Gán nhãn lại ảnh</a>' if path == "/review" else '<a href="/label">Gán nhãn</a>'
    navigation = navigation.replace("{{label_link}}", label_link)
    navigation = navigation.replace(f'<a href="{path}">', f'<a href="{path}" aria-current="page">')
    page = (root / PAGES[path]).read_text(encoding="utf-8").replace("{{navigation}}", navigation)
    review_link = '<a class="button" href="/review">Duyệt lại ảnh</a>' if review_enabled else ""
    return page.replace("{{review_link}}", review_link).encode()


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


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def reply(self, code, body, content_type="application/json", *, headers=None):
        monitoring = getattr(self.server, "monitoring", None)
        start = getattr(self, "prediction_start", None)
        if monitoring is not None and start is not None:
            try:
                monitoring.record(code, (perf_counter() - start) * 1000,
                                  getattr(self, "prediction_confidence", None))
            except sqlite3.Error:
                LOGGER.exception("Could not record prediction metrics")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        try:
            route = urlsplit(self.path)
        except ValueError:
            self.reply(400, b'{"error":"Invalid URL."}')
            return
        if route.path == "/review" or route.path.startswith("/api/review/"):
            self.review_request(route.path)
            return
        if route.path in PAGES:
            self.reply(200, render_page(route.path, review_enabled=self.server.review is not None),
                       "text/html; charset=utf-8")
        elif route.path in {"/demo.css", "/demo/blocks.js", "/demo/azure/setup.js",
                             "/demo/azure/status.js", "/demo/label.js", "/demo/models.js"}:
            relative = route.path.removeprefix("/demo/") if route.path.startswith("/demo/") else "demo.css"
            asset = Path(__file__).parent / relative
            mime = "text/css" if asset.suffix == ".css" else "text/javascript"
            self.reply(200, asset.read_bytes(), f"{mime}; charset=utf-8")
        elif route.path == "/api/model":
            self.reply(200, json.dumps(self.model_status()).encode())
        elif route.path in {"/api/operations/azure", "/api/operations/github", "/api/operations/builds"}:
            source = route.path.rsplit("/", 1)[-1]
            self.operation_list({"azure": self.workspace_jobs, "github": github_runs, "builds": local_builds}[source])
        elif route.path == "/api/operations/training":
            self.operation_list(self.training_runs)
        elif route.path == "/api/operations/azure/submit":
            inputs = azure_submit.inputs()
            self.reply(200, json.dumps({"inputs": inputs,
                                        "revision": azure_submit.revision(inputs) if inputs else None}).encode())
        elif route.path == "/api/operations/training-log":
            self.run_log(route, self.training_log)
        elif route.path == "/api/operations/build-log":
            self.run_log(route, local_build_log)
        elif route.path == "/api/operations/log":
            self.operation_log(route)
        elif route.path == "/api/monitoring/review":
            self.review_summary()
        elif route.path in {"/api/monitoring", "/api/monitoring/azure", "/api/monitoring/live"}:
            self.monitoring_snapshot(route)
        else:
            self.reply(404, b'{"error":"Unknown route."}')

    def review_request(self, path, *, write=False):
        review = getattr(self.server, "review", None)
        if review is None:
            status = 503
            error = "Chưa cấu hình lô duyệt và dự án Label Studio."
        else:
            from demo.review import ReviewConflict

            try:
                review = self.authenticate_reviewer(review)
            except HTTPError as exc:
                if exc.code in (403, 404):
                    self.reply(403, b'{"error":"Label Studio denied access to this review project."}')
                    return
                if exc.code != 401:
                    self.reply(502, b'{"error":"Label Studio login unavailable."}')
                    return
                review = None
            except (OSError, RuntimeError):
                self.reply(502, b'{"error":"Label Studio login unavailable."}')
                return
            if review is None:
                self.reply(401, b'{"error":"Reviewer login required."}', headers={
                    "WWW-Authenticate": 'Basic realm="eKYC Label Studio", charset="UTF-8"'
                })
                return

            try:
                if path == "/review" and not write:
                    self.reply(200, render_page(path), "text/html; charset=utf-8")
                    return
                if path == "/api/review/tasks":
                    if write:
                        if (self.headers.get_content_type() != "application/json"
                                or self.headers.get("X-EKYC-Review") != "1"):
                            self.reply(415, b'{"error":"Expected a review request."}')
                            return
                        body = self.read_payload(4096, b'{"error":"Review exceeds the size limit."}')
                        if body is None:
                            return
                        data = json.loads(body)
                        if not isinstance(data, dict) or set(data) != {"event_id", "label", "quality"} or any(
                            not isinstance(data[key], str) for key in ("event_id", "label")
                        ) or data["quality"] is not None and not isinstance(data["quality"], str):
                            raise ValueError("Nhãn không hợp lệ.")
                        result = review.save(**data)
                    else:
                        result = {"events": review.list()}
                    self.reply(200, json.dumps(result).encode())
                    return
                if path.startswith("/api/review/image/") and not write:
                    event_id = path.rsplit("/", 1)[-1]
                    if event_id in review.events:
                        image, mime = review.image(event_id)
                        self.reply(200, image, mime)
                        return
                status, error = 404, "Không tìm thấy tác vụ."
            except ReviewConflict as exc:
                status, error = 409, str(exc)
            except (ValueError, RecursionError) as exc:
                status, error = (400, str(exc)) if write else (502, "Dữ liệu Label Studio không hợp lệ.")
            except (OSError, KeyError, TypeError):
                status, error = 502, "Không đọc hoặc lưu được tác vụ trên Label Studio. Có thể thử lại."
        self.reply(status, json.dumps({"error": error}).encode())

    def authenticate_reviewer(self, review):
        authorization = self.headers.get("Authorization", "")
        if self.server.review_auth is not None:
            return review if compare_digest(authorization.encode(), self.server.review_auth) else None
        scheme, _, payload = authorization.partition(" ")
        if scheme.lower() != "basic" or len(payload) > 4096:
            return None
        try:
            email, separator, password = b64decode(payload, validate=True).decode().partition(":")
        except (Base64Error, ValueError):
            return None
        if separator and email and password:
            return review.for_reviewer(email.strip(), password)
        return None

    def monitoring_snapshot(self, route):
        windows = parse_qs(route.query, keep_blank_values=True).get("window", ["1h"])
        if len(windows) != 1 or windows[0] not in WINDOWS:
            self.reply(400, b'{"error":"Unknown monitoring window."}')
            return
        if route.path.endswith("/live"):
            self.live_metrics(windows[0])
            return
        try:
            if route.path.endswith("/azure"):
                metrics = azure_snapshot(windows[0])
            else:
                metrics = self.metrics(windows[0])
        except (OSError, sqlite3.Error, subprocess.SubprocessError, ValueError, KeyError, TypeError):
            LOGGER.warning("Monitoring data unavailable for %s", route.path)
            self.reply(503, b'{"error":"Monitoring data unavailable."}')
            return
        self.reply(200, json.dumps(metrics).encode())

    def metrics(self, window):
        metrics = self.server.monitoring.snapshot(
            window, self.server.review_queue, self.server.label_studio_url
        )
        review = getattr(self.server, "review", None)
        studio_url = self.server.label_studio_url.rstrip("/")
        metrics["label_studio_project_url"] = f"{studio_url}/projects/{review.project}/data" if review else None
        return metrics

    def review_summary(self):
        review = getattr(self.server, "review", None)
        summary = None
        if review is not None:
            try:
                summary = review.summary()
            except (OSError, ValueError, KeyError, TypeError, RuntimeError):
                self.reply(503, b'{"error":"Label Studio status unavailable."}')
                return
        self.reply(200, json.dumps({"summary": summary}).encode())

    def operation_list(self, load):
        try:
            runs = load()
        except (OSError, RuntimeError, subprocess.SubprocessError, ValueError, KeyError, TypeError,
                training.TrainingUnavailable) as exc:
            message = "Không lấy được dữ liệu mới từ nguồn."
            if load == self.workspace_jobs:
                message = "Không đọc được Azure ML Jobs. Kiểm tra phiên Azure và quyền đọc workspace."
            elif load is github_runs and isinstance(exc, HTTPError):
                if exc.headers.get("X-RateLimit-Remaining") == "0":
                    message = "GitHub API đã hết lượt truy vấn. Chờ làm mới hạn mức hoặc cấu hình GH_TOKEN."
                elif exc.code in (401, 403, 404):
                    message = "Kiểm tra tên repository và quyền đọc GitHub Actions của GH_TOKEN."
            LOGGER.warning("Could not load %s (%s)", load.__name__, type(exc).__name__)
            self.reply(503, json.dumps({"error": message}).encode())
            return
        self.reply(200, json.dumps({"runs": runs}).encode())

    def workspace_connection(self):
        setup = self.server.azure_setup
        if setup is None or setup.login_status()["state"] != "connected":
            return None, None
        selected = setup.selected_workspace() or self.server.azure_boot.snapshot()["resources"]
        if selected is None:
            available = [
                {"subscription": sub["id"], "group": row["group"], "workspace": row["name"]}
                for sub in setup.catalog() for row in sub["workspaces"]
            ]
            if len(available) != 1:
                return None, None
            selected = setup.select_workspace(available[0])
        return ([setup.cli, "ml", "job"], [*setup.scope(selected), "--only-show-errors"]), setup.env

    def workspace_jobs(self):
        command, env = self.workspace_connection()
        return azure_jobs(command, env=env)

    def training_runs(self):
        training.reconcile()
        return local_runs(training.training_root())

    def training_log(self, run_id):
        training.reconcile()
        return local_run_log(training.training_root(), run_id, "training.log")

    def run_log(self, route, load):
        names = parse_qs(route.query).get("run", [])
        try:
            if len(names) != 1:
                raise ValueError("Expected one run ID")
            result = load(names[0])
        except ValueError:
            self.reply(400, b'{"error":"Invalid run ID."}')
            return
        except (OSError, training.TrainingUnavailable):
            self.reply(404, b'{"error":"Log unavailable."}')
            return
        self.reply(200, json.dumps(result).encode())

    def start_events(self):
        self.connection.settimeout(8)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()

    def emit(self, event, data):
        self.wfile.write(f"event: {event}\ndata: {json.dumps(data)}\n\n".encode())
        self.wfile.flush()

    def live_metrics(self, window):
        self.start_events()
        previous = None
        until = perf_counter() + 90
        try:
            while perf_counter() < until:
                try:
                    metrics = self.metrics(window)
                except (sqlite3.Error, OSError):
                    self.emit("unavailable", None)
                    return
                if metrics != previous:
                    self.emit("snapshot", metrics)
                    previous = metrics
                else:
                    self.emit("heartbeat", None)
                sleep(1)
        except OSError:
            pass

    def operation_log(self, route):
        names = parse_qs(route.query).get("job", [])
        try:
            context, env = self.workspace_connection() if len(names) == 1 else (None, None)
            command = azure_log_command(names[0], context) if len(names) == 1 else None
        except (OSError, RuntimeError, ValueError, KeyError, TypeError):
            command = None
        if command is None:
            self.reply(400, b'{"error":"Invalid job name or workspace configuration."}')
            return
        if not LOG_SLOTS.acquire(blocking=False):
            self.reply(429, b'{"error":"Too many open log streams."}')
            return
        try:
            self.start_events()
            try:
                with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      stdin=subprocess.DEVNULL, env=env) as process:
                    try:
                        message = stream_logs(process, self.emit)
                    finally:
                        if process.poll() is None:
                            process.kill()
                self.emit("end", message)
            except (FileNotFoundError, subprocess.SubprocessError):
                self.emit("end", "Không đọc được luồng log Azure CLI.")
        except OSError:
            pass
        finally:
            LOG_SLOTS.release()

    def read_payload(self, limit, size_error):
        lengths = self.headers.get_all("Content-Length", [])
        if (self.headers.get_all("Transfer-Encoding") or len(lengths) != 1
                or not lengths[0].isascii() or not lengths[0].isdecimal()):
            self.reply(400, b'{"error":"Expected one valid Content-Length header."}')
            return
        length = lengths[0].lstrip("0") or "0"
        size = int(length) if len(length) <= len(str(limit)) else limit + 1
        if not 0 < size <= limit:
            self.reply(413, size_error)
            return
        try:
            self.connection.settimeout(UPLOAD_TIMEOUT_SECONDS)
            payload = self.rfile.read(size)
            if len(payload) != size:
                self.reply(400, b'{"error":"Image upload was incomplete."}')
                return
            return payload
        except TimeoutError:
            self.reply(408, b'{"error":"Image upload timed out."}')

    def do_POST(self):
        queue = getattr(self.server, "review_queue", None)
        if self.path.startswith("/api/models/"):
            self.model_request(self.path.removeprefix("/api/models/"))
        elif self.path.startswith("/api/label/"):
            self.label_request(self.path.rsplit("/", 1)[-1])
        elif self.path.startswith("/api/azure-setup/"):
            self.azure_setup(self.path.rsplit("/", 1)[-1])
        elif self.path == "/api/operations/training":
            self.start_training()
        elif self.path == "/api/operations/azure/submit":
            self.submit_azure()
        elif self.path == "/api/review/tasks":
            self.review_request(self.path, write=True)
        elif self.path == "/report" and queue is not None:
            self.report(queue)
        elif self.path == "/predict":
            self.prediction_start = perf_counter()
            self.prediction_confidence = None
            self.predict(queue)
        else:
            self.reply(404, b'{"error":"Unknown route."}')

    def local_operator_request(self, header, *, allow_body=False):
        host = self.headers.get("Host")
        port = self.server.server_port
        origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
        if (host is None or f"http://{host}" not in origins
                or self.headers.get("Origin") not in (None, f"http://{host}")
                or self.headers.get(header) != "1"):
            self.reply(403, b'{"error":"Local operator request required."}')
            return False
        if (not allow_body and self.headers.get("Content-Length", "0") != "0"
                or self.headers.get("Transfer-Encoding")):
            self.reply(400, b'{"error":"Expected an empty request."}')
            return False
        return True

    def operator_json(self, header):
        if not self.local_operator_request(header, allow_body=True):
            return None
        if self.headers.get_content_type() != "application/json":
            self.reply(415, b'{"error":"Expected application/json."}')
            return None
        body = self.read_payload(4096, b'{"error":"Expected a small JSON request."}')
        if body is None:
            return None
        try:
            data = json.loads(body)
            if isinstance(data, dict):
                return data
        except (ValueError, RecursionError):
            pass
        self.reply(400, b'{"error":"Expected a JSON object."}')
        return None

    def model_status(self):
        active = self.server.active_model
        if active is None and os.getenv("EKYC_SCORING_URL", "").strip():
            active = {"source": "endpoint", "name": "Endpoint dự đoán"}
        return {"active": active, "error": self.server.model_error}

    def model_request(self, action):
        data = self.operator_json("X-EKYC-Model")
        if data is None:
            return
        if action not in {"catalog", "activate"}:
            self.reply(404, b'{"error":"Unknown model action."}')
            return
        try:
            bundles = available_bundles(self.server.runs)
            if action == "activate":
                bundle_id = data.get("id")
                if not isinstance(bundle_id, str) or bundle_id not in bundles:
                    raise ValueError("Không tìm thấy bundle. Hãy làm mới danh sách rồi chọn lại.")
                activate_bundle(self.server, bundles[bundle_id], source="local",
                                name=bundle_id.split("/", 1)[1], bundle_id=bundle_id)
            result = self.model_status()
            if action == "catalog":
                result["bundles"] = list(bundles)
            self.reply(200, json.dumps(result).encode())
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            LOGGER.warning("Could not use local model: %s", exc)
            error = str(exc) if isinstance(exc, ValueError) else "Không đọc được bundle. Kiểm tra hai tệp của mô hình."
            self.reply(400, json.dumps({"error": error}).encode())

    def label_request(self, action):
        data = self.operator_json("X-EKYC-Label")
        if data is None:
            return
        page = self.server.labeling_page
        try:
            with page.lock:
                if action == "batches":
                    result = page.batches()
                elif action == "coverage":
                    result = {"missing": reviewed_training.initial_coverage(page.dataset, page.initial_reviews())}
                elif action == "train":
                    if data.get("confirmed") is not True:
                        raise ValueError("Hãy phê duyệt dữ liệu trước khi gửi job.")
                    result = reviewed_training.enqueue(
                        self.server.azure_setup, self.server.azure_boot, page, data["batch"])
                elif action in {"tasks", "image", "save", "export"}:
                    result = self.label_task_action(page, action, data)
                    if result is None:
                        return
                else:
                    self.reply(404, b'{"error":"Unknown labeling action."}')
                    return
                self.reply(200, json.dumps(result).encode())
        except (KeyError, TypeError, ValueError, RecursionError) as exc:
            self.reply(400, json.dumps({"error": str(exc)}).encode())
        except (OSError, RuntimeError) as exc:
            LOGGER.warning("Label Studio request failed (%s)", type(exc).__name__)
            self.reply(502, json.dumps({"error": "Không kết nối được Label Studio. Kiểm tra dịch vụ review và thử lại."}).encode())

    def label_task_action(self, page, action, data):
        tasks = page.tasks(data["batch"])
        if action == "tasks":
            return page.task_status(tasks)
        if action == "export":
            return list(tasks.values())
        task = tasks[data["image_id"]]
        if action == "image":
            self.reply(200, *page.image(task))
            return None
        page.save(task, data["label"], data.get("quality"))
        return {"saved": True}

    def azure_setup(self, action):
        data = self.operator_json("X-EKYC-Azure-Setup")
        if data is None:
            return
        setup = self.server.azure_setup
        if setup is None:
            if action == "status":
                self.reply(200, b'{"result":{"state":"unavailable"}}')
                return
            message = "Hãy khởi động ứng dụng với compose.azure.yaml để bật Azure CLI."
            self.reply(503, json.dumps({"error": message}).encode())
            return
        try:
            if action == "login":
                result = setup.start_login()
            elif action == "logout":
                result = setup.logout()
            elif action == "status":
                result = setup.login_status()
            elif action == "boot":
                result = self.server.azure_boot.snapshot()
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
                result = azure_workspace.inventory(setup, data)
            elif action == "completed-jobs":
                result = setup.completed_jobs(setup.scope(data))
            elif action in {"create", "delete-group", "configure-boot", "reuse-job"}:
                if not setup.operation_lock.acquire(blocking=False):
                    self.reply(409, b'{"error":"An Azure setup operation is already running."}')
                    return
                try:
                    if action == "create":
                        result = setup.create_workspace(data)
                    elif action == "delete-group":
                        result = azure_workspace.delete(setup, data, self.detach_azure_group)
                        setup.forget_group(setup.subscription(data), result["group"])
                    elif action == "reuse-job":
                        scope = setup.scope(data)
                        job = setup.name(data, "job")
                        info = setup.command("ml", "job", "show", *scope, "--name", job)
                        if info.get("status") != "Completed" or "model_bundle" not in (info.get("outputs") or {}):
                            raise ValueError("Hãy chọn job đã hoàn tất có output model_bundle.")
                        setup.load_job_bundle(scope, job, lambda bundle: activate_bundle(
                            self.server, bundle, source="azure", name=job))
                        result = self.model_status()
                    else:
                        self.server.azure_boot.configure(data)
                        setup.select_workspace(data)
                        result = self.server.azure_boot.snapshot()
                finally:
                    setup.operation_lock.release()
            else:
                self.reply(404, b'{"error":"Unknown Azure setup action."}')
                return
            self.reply(200, json.dumps({"result": result}).encode())
        except (KeyError, TypeError, ValueError) as exc:
            self.reply(400, json.dumps({"error": str(exc)}).encode())
        except (ImportError, OSError, RuntimeError):
            LOGGER.exception("Azure setup failed")
            self.reply(502, json.dumps({"error": "Thiết lập Azure chưa thành công. Kiểm tra quyền, quota hoặc bundle."}).encode())

    def detach_azure_group(self, subscription, group):
        job = self.server.azure_boot.job
        if self.server.azure_boot.detach_group(subscription, group):
            with self.server.model_lock:
                active = self.server.active_model
                if active and active["source"] == "azure" and active["name"] == job:
                    self.server.local_score = self.server.active_model = None
                    if self.server.monitoring_threshold is None:
                        self.server.monitoring.threshold = 0.7

    def submit_azure(self):
        if not self.local_operator_request("X-EKYC-Azure-Approval"):
            return
        config = azure_submit.inputs()
        if config is None:
            self.reply(409, json.dumps({"error": "Cần cấu hình compute và data asset đã duyệt."}).encode())
            return
        if self.headers.get("X-EKYC-Azure-Inputs") != azure_submit.revision(config):
            self.reply(409, json.dumps({"error": "Cấu hình đã thay đổi. Hãy tải lại trang trước khi phê duyệt."}).encode())
            return
        try:
            result = azure_submit.submit(config)
        except RuntimeError as exc:
            self.reply(502, json.dumps({"error": str(exc)}).encode())
        except (OSError, subprocess.SubprocessError):
            self.reply(502, json.dumps({"error": "Không gửi được yêu cầu Azure. Kiểm tra Azure CLI."}).encode())
        else:
            self.reply(200 if result["existing"] else 202, json.dumps(result).encode())

    def start_training(self):
        if not self.local_operator_request("X-EKYC-Training"):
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
        self.reply(code, json.dumps(result).encode())

    def predict(self, queue):
        if self.headers.get_content_type() not in {"image/jpeg", "image/png"}:
            self.reply(415, b'{"error":"Choose a JPEG or PNG image."}')
            return
        start = perf_counter()
        image = self.read_payload(MAX_IMAGE_BYTES, b'{"error":"Choose an image between 1 byte and 8 MiB."}')
        if image is None:
            return
        headers = {}
        try:
            body = encode_image(image)
            local_score = getattr(self.server, "local_score", None)
            if local_score is None:
                if not os.getenv("EKYC_SCORING_URL", "").strip():
                    raise ScoringError(
                        "Chưa có mô hình dự đoán. Mở Mô hình để kích hoạt bundle.",
                        status=503,
                    )
                result = score(body)
            else:
                try:
                    result = local_score(body)
                except ValueError as exc:
                    raise ScoringError(str(exc), status=400) from exc
            self.prediction_confidence = result.get("confidence")
            status = 200
            if queue is not None:
                review_status, token = queue.record_prediction(image, result)
                if live := getattr(self.server, "live_review", None):
                    event_id = sha256(image).hexdigest()
                    if result["needs_review"] and (event_id in queue.allowlist or event_id in live.audit):
                        review_url = self.send_live_review(event_id, queue)
                        review_status = "label_studio" if review_url else "dispatch_pending"
                        if review_url:
                            headers["X-EKYC-Review-URL"] = review_url
                headers["X-EKYC-Review-Status"] = review_status
                if token is not None:
                    headers["X-EKYC-Report-Token"] = token
        except ScoringError as exc:
            status = exc.status
            result = {"error": str(exc)}
        except OSError:
            self.queue_failure()
            return
        LOGGER.info("predict status=%d duration_ms=%.1f", status, (perf_counter() - start) * 1000)
        self.reply(status, json.dumps(result).encode(), headers=headers)

    def report(self, queue):
        if self.headers.get_content_type() != "application/json":
            self.reply(415, b'{"error":"Expected a JSON report."}')
            return
        body = self.read_payload(4096, b'{"error":"Report body exceeds the size limit."}')
        if body is None:
            return
        try:
            report = json.loads(body)
            if not isinstance(report, dict) or set(report) != {"token"} or not isinstance(report["token"], str):
                raise ValueError("Expected a token")
        except (ValueError, RecursionError):
            self.reply(400, b'{"error":"Expected one report token."}')
            return
        receipt = queue.open_receipt(report["token"])
        if receipt is None or receipt[0] not in queue.allowlist:
            self.reply(403, b'{"error":"Report token is invalid. Score the image again."}')
            return
        digest, prediction = receipt
        try:
            queue.enqueue(digest, prediction, "reported_incorrect")
        except OSError:
            self.queue_failure()
            return
        result = {"event_id": digest, "status": "queued"}
        if getattr(self.server, "live_review", None):
            result["review_url"] = self.send_live_review(digest, queue)
        self.reply(200, json.dumps(result).encode())

    def send_live_review(self, digest, queue):
        try:
            return self.server.live_review.send(digest, queue.allowlist)
        except (OSError, ValueError, KeyError, TypeError):
            LOGGER.warning("Could not dispatch allowlisted image to Label Studio")
            return None

    def queue_failure(self):
        LOGGER.warning("review_queue status=503")
        self.reply(503, b'{"error":"Review queue is unavailable. Retry the request."}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--model-bundle", type=Path, default=os.getenv("EKYC_MODEL_BUNDLE") or None)
    parser.add_argument("--review-queue", type=Path, default=os.getenv("EKYC_REVIEW_QUEUE") or None)
    parser.add_argument("--review-manifest", type=Path, default=os.getenv("EKYC_REVIEW_MANIFEST") or None)
    parser.add_argument("--review-dataset-root", type=Path, default=os.getenv("EKYC_REVIEW_DATASET_ROOT") or None)
    parser.add_argument("--monitoring-db", type=Path, default=Path("runs/monitoring.sqlite3"))
    parser.add_argument("--monitoring-threshold", type=float)
    parser.add_argument("--label-studio-url", default=os.getenv(
        "EKYC_LABEL_STUDIO_URL", "http://127.0.0.1:8080"
    ))
    parser.add_argument("--label-studio-public-url", default=os.getenv("EKYC_LABEL_STUDIO_PUBLIC_URL") or None)
    parser.add_argument("--review-batch", type=Path, default=os.getenv("EKYC_REVIEW_BATCH") or None)
    parser.add_argument("--label-studio-project", type=int, default=os.getenv("EKYC_LABEL_STUDIO_PROJECT") or None)
    parser.add_argument("--live-review-project", type=int, default=os.getenv("EKYC_LIVE_REVIEW_PROJECT") or None)
    parser.add_argument("--review-audit-manifest", type=Path, default=os.getenv("EKYC_REVIEW_AUDIT_MANIFEST") or None)
    args = parser.parse_args()
    if args.monitoring_threshold is not None and not 0 <= args.monitoring_threshold <= 1:
        parser.error("--monitoring-threshold must be between 0 and 1.")
    try:
        for studio_url in (args.label_studio_url, args.label_studio_public_url or args.label_studio_url):
            label_studio = urlsplit(studio_url)
            if label_studio.scheme not in {"https", "http"} or not label_studio.hostname:
                raise ValueError("Use an HTTP(S) URL for Label Studio.")
    except ValueError as exc:
        parser.error(str(exc))
    config = (args.review_queue, args.review_manifest, args.review_dataset_root)
    if any(config) and not all(config):
        parser.error("Configure all three review options together.")
    review = None
    auth = None
    if args.review_batch is not None or args.label_studio_project is not None:
        token = os.getenv("EKYC_LABEL_STUDIO_TOKEN")
        password = os.getenv("EKYC_REVIEW_PASSWORD")
        studio_account = (os.getenv("EKYC_LABEL_STUDIO_EMAIL"), os.getenv("EKYC_LABEL_STUDIO_PASSWORD"))
        credentials = studio_account if not token and all(studio_account) else None
        if not (args.review_batch and args.label_studio_project):
            parser.error("In-app review needs a batch and Label Studio project.")
        if token:
            if not password:
                parser.error("Token-based review needs EKYC_REVIEW_PASSWORD.")
            reviewer = os.getenv("EKYC_REVIEW_USER", "reviewer")
            auth = b"Basic " + b64encode(f"{reviewer}:{password}".encode())
    try:
        cli = shutil.which(os.getenv("EKYC_AZ_CLI", "az"))
        azure_setup = AzureSetup(cli, args.monitoring_db.parent) if cli else None
        azure_boot = AzureBoot(azure_setup, lambda bundle: activate_bundle(
            server, bundle, source="azure", name=azure_boot.job)) if azure_setup else None
        if args.review_batch is not None:
            from demo.review import Review

            review = Review(args.review_batch, args.label_studio_url, args.label_studio_project, token,
                            personal=os.getenv("EKYC_LABEL_STUDIO_TOKEN_TYPE") == "personal", credentials=credentials)
        queue = ReviewQueue(*config) if all(config) else None
        live_review = None
        if args.live_review_project is not None:
            from demo.live_review import LiveReview

            login = (os.getenv("EKYC_LABEL_STUDIO_EMAIL"), os.getenv("EKYC_LABEL_STUDIO_PASSWORD"))
            if queue is None or args.live_review_project < 1 or not all(login):
                raise ValueError("Live review requires an allowlist, a project and a Label Studio account.")
            live_review = LiveReview(args.label_studio_url, args.label_studio_public_url or args.label_studio_url,
                                     args.live_review_project, args.review_dataset_root, login,
                                     args.review_audit_manifest)
            if live_review.audit.keys() & queue.allowlist.keys():
                raise ValueError("The review-only allowlist must be separate from training images.")
        monitoring = Monitoring(args.monitoring_db, 0.7 if args.monitoring_threshold is None
                                else args.monitoring_threshold)
    except (ImportError, OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        parser.error(str(exc))
    logging.basicConfig(level=logging.INFO)
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        server.local_score = None
        server.active_model = None
        server.model_error = ""
        server.model_lock = Lock()
        server.monitoring_threshold = args.monitoring_threshold
        server.runs = args.monitoring_db.parent
        server.azure_setup = azure_setup
        server.azure_boot = azure_boot
        server.review_queue = queue
        server.live_review = live_review
        server.review = review
        server.review_auth = auth
        server.monitoring = monitoring
        server.label_studio_url = args.label_studio_public_url or args.label_studio_url
        server.labeling_page = LabelingPage(args.label_studio_url, args.monitoring_db.parent, Path("dataset"))
        if args.model_bundle is not None:
            try:
                activate_bundle(server, args.model_bundle, source="local", name=args.model_bundle.name)
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                LOGGER.warning("Could not load configured model bundle: %s", exc)
                server.model_error = "Không nạp được bundle trong EKYC_MODEL_BUNDLE. Hãy chọn lại mô hình."
        LOGGER.info("Demo listening on http://%s:%d", args.host, server.server_port)
        if server.azure_boot is not None:
            azure_setup.on_login = server.azure_boot.start
            server.azure_boot.start()
        server.serve_forever()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
