"""Run the webapp from the repository root with python -m webapp.server."""

import argparse
from base64 import b64encode
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import shutil
import sqlite3
from threading import Lock, Thread
from time import perf_counter
from urllib.parse import urlsplit

from .azure import routes as azure
from .azure.boot import AzureBoot
from .azure.setup import AzureSetup
from .labeling import routes as labeling
from .labeling.intake import ReviewIntake
from .labeling.live_review import LiveReview
from .labeling.projects import LabelingPage
from .labeling.review import Review
from .labeling.review_queue import ReviewQueue
from .operations import routes as operations
from .operations.metrics import Monitoring
from .prediction import routes as prediction
from .prediction.models import activate_bundle, activate_endpoint, receive_azure_bundle

LOGGER = logging.getLogger("ekyc.webapp")
UPLOAD_TIMEOUT_SECONDS = 15
ROOT = Path(__file__).parent
PAGES = {
    "/": "prediction/index.html",
    "/models": "prediction/models.html",
    "/label": "labeling/label.html",
    "/review": "labeling/review.html",
    "/monitoring": "operations/monitoring.html",
    "/azure-setup": "azure/setup.html",
}
ASSETS = {
    "/assets/api.js": "assets/api.js",
    "/assets/styles.css": "assets/styles.css",
    "/assets/blocks.js": "assets/blocks.js",
    "/assets/models.js": "prediction/models.js",
    "/assets/label.js": "labeling/label.js",
    "/assets/azure/setup.js": "azure/setup.js",
    "/assets/azure/status.js": "azure/status.js",
}
GET = {
    "/api/model": prediction.model_snapshot,
    "/api/monitoring": operations.monitoring_snapshot,
    "/api/monitoring/azure": operations.monitoring_snapshot,
    "/api/monitoring/live": operations.monitoring_snapshot,
    "/api/monitoring/review": operations.review_summary,
    "/api/operations/azure": operations.operation_list,
    "/api/operations/github": operations.operation_list,
    "/api/operations/builds": operations.operation_list,
    "/api/operations/training": operations.operation_list,
    "/api/operations/azure/submit": azure.submit_inputs,
    "/api/operations/training-log": operations.run_log,
    "/api/operations/build-log": operations.run_log,
    "/api/operations/log": operations.operation_log,
}
POST = {
    "/predict": prediction.predict,
    "/report": prediction.report,
    "/review-intake": prediction.review_intake,
    "/api/operations/training": operations.start_training,
    "/api/operations/azure/submit": azure.submit_azure,
}
POST_ACTIONS = {
    "/api/models/": prediction.model_request,
    "/api/label/": labeling.label_request,
    "/api/azure-setup/": azure.azure_setup,
}

PUBLIC_DEMO_POST = {
    "/predict", "/report", "/review-intake", "/api/models/catalog",
    *("/api/label/" + action for action in
      ("intake-status", "batches", "project", "coverage", "tasks", "image", "export")),
    *("/api/azure-setup/" + action for action in
      ("status", "boot", "catalog", "locations", "groups", "group-inventory", "completed-jobs")),
}


def render_page(path, *, review_enabled=False):
    navigation = (ROOT / "assets/navigation.html").read_text(encoding="utf-8")
    label_link = '<a href="/review">Gán nhãn lại ảnh</a>' if path == "/review" else '<a href="/label">Gán nhãn</a>'
    navigation = navigation.replace("{{label_link}}", label_link)
    navigation = navigation.replace(f'<a href="{path}">', f'<a href="{path}" aria-current="page">')
    page = (ROOT / PAGES[path]).read_text(encoding="utf-8").replace("{{navigation}}", navigation)
    review_link = '<a class="button" href="/review">Duyệt lại ảnh</a>' if review_enabled else ""
    return page.replace("{{review_link}}", review_link).encode()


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

    def reply_json(self, code, data, *, headers=None):
        self.reply(code, json.dumps(data).encode(), headers=headers)

    def page(self, path):
        self.reply(200, render_page(path, review_enabled=self.server.review is not None),
                   "text/html; charset=utf-8")

    def do_GET(self):
        if self.path == "/healthz":
            self.reply_json(200, {"status": "ok"})
            return
        if not self.cloud_access():
            return
        try:
            route = urlsplit(self.path)
        except ValueError:
            self.reply(400, b'{"error":"Invalid URL."}')
            return
        path = route.path
        if path == "/review" or path.startswith("/api/review/"):
            labeling.review_request(self, path)
        elif path in PAGES:
            self.page(path)
        elif asset := ASSETS.get(path):
            mime = "text/css" if path.endswith(".css") else "text/javascript"
            self.reply(200, (ROOT / asset).read_bytes(), f"{mime}; charset=utf-8")
        elif handle := GET.get(path):
            handle(self, route)
        else:
            self.reply(404, b'{"error":"Unknown route."}')

    def do_POST(self):
        if not self.cloud_access():
            return
        if handle := POST.get(self.path):
            handle(self)
            return
        if self.path == "/api/review/tasks":
            labeling.review_request(self, self.path, write=True)
            return
        for prefix, handle in POST_ACTIONS.items():
            if self.path.startswith(prefix):
                action = self.path.removeprefix(prefix)
                handle(self, action if prefix == "/api/models/" else action.rsplit("/", 1)[-1])
                return
        self.reply(404, b'{"error":"Unknown route."}')

    def cloud_access(self):
        expected = getattr(self.server, "cloud_auth", None)
        if expected is None or compare_digest(self.headers.get("Authorization", "").encode(), expected):
            return True
        if getattr(self.server, "cloud_public_demo", False):
            if self.command == "GET" or self.path in PUBLIC_DEMO_POST:
                return True
            self.reply_json(403, {"error": "Thao tác thay đổi cấu hình, nhãn hoặc huấn luyện chỉ dành cho người quản trị."})
            return False
        self.reply_json(401, {"error": "Cloud sign-in required."}, headers={
            "WWW-Authenticate": 'Basic realm="eKYC Cloud", charset="UTF-8"'
        })
        return False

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

    def local_operator_request(self, header, *, allow_body=False):
        host = self.headers.get("Host")
        port = self.server.server_port
        public_origin = getattr(self.server, "cloud_origin", None)
        origins = {public_origin} if public_origin else {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
        if public_origin:
            origins.update(getattr(self.server, "cloud_additional_origins", set()))
        request_origin = f"https://{host}" if public_origin else f"http://{host}"
        if (host is None or request_origin not in origins
                or self.headers.get("Origin") not in ({None, *origins} if public_origin else {None, request_origin})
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
    cloud_origin = os.getenv("EKYC_PUBLIC_ORIGIN", "").rstrip("/") or None
    cloud_auth = None
    cloud_additional_origins = set()
    if cloud_origin:
        origin = urlsplit(cloud_origin)
        username, password = os.getenv("EKYC_WEB_USERNAME", ""), os.getenv("EKYC_WEB_PASSWORD", "")
        if (origin.scheme != "https" or not origin.hostname or origin.path
                or origin.query or origin.fragment or origin.username or origin.password
                or not username or ":" in username or len(password) < 20):
            parser.error("Cloud mode needs an HTTPS origin, username and password of at least 20 characters.")
        cloud_auth = b"Basic " + b64encode(f"{username}:{password}".encode())
        cloud_additional_origins = {item.strip().rstrip("/") for item in
                                    os.getenv("EKYC_ADDITIONAL_PUBLIC_ORIGINS", "").split(",") if item.strip()}
        for value in cloud_additional_origins:
            parsed = urlsplit(value)
            if (parsed.scheme != "https" or not parsed.hostname or parsed.path or parsed.query
                    or parsed.fragment or parsed.username or parsed.password):
                parser.error("Additional cloud origins must be HTTPS origins without paths.")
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
    studio_account = (os.getenv("EKYC_LABEL_STUDIO_EMAIL"), os.getenv("EKYC_LABEL_STUDIO_PASSWORD"))
    if any(value is not None and value < 1 for value in (args.label_studio_project, args.live_review_project)):
        parser.error("Use a positive Label Studio project ID.")
    if args.review_batch is not None:
        token = os.getenv("EKYC_LABEL_STUDIO_TOKEN")
        password = os.getenv("EKYC_REVIEW_PASSWORD")
        credentials = studio_account if not token and all(studio_account) else None
        if not (args.review_batch and args.label_studio_project):
            parser.error("In-app review needs a batch and Label Studio project.")
        if token:
            if not password:
                parser.error("Token-based review needs EKYC_REVIEW_PASSWORD.")
            reviewer = os.getenv("EKYC_REVIEW_USER", "reviewer")
            auth = b"Basic " + b64encode(f"{reviewer}:{password}".encode())
    try:
        labeling_page = LabelingPage(args.label_studio_url, args.monitoring_db.parent, Path("dataset"),
                                     project_id=args.label_studio_project, legacy_project=args.live_review_project,
                                     credentials=studio_account if all(studio_account) else None)
        cli = shutil.which(os.getenv("EKYC_AZ_CLI", "az"))
        azure_setup = AzureSetup(cli, args.monitoring_db.parent) if cli else None
        if azure_setup and os.getenv("EKYC_AZURE_MANAGED_IDENTITY_CLIENT_ID"):
            azure_setup.start_login()
            if os.getenv("EKYC_SCORING_URL") and not os.getenv("EKYC_SCORING_KEY"):
                scope = azure_setup.scope({"subscription": os.environ["AZ_SUBSCRIPTION"],
                                           "group": os.environ["AZ_RESOURCE_GROUP"],
                                           "workspace": os.environ["AZ_WORKSPACE"]})
                credentials = azure_setup.command("ml", "online-endpoint", "get-credentials", *scope,
                                                  "--name", azure_setup.name({"endpoint": os.environ["AZ_ENDPOINT"]}, "endpoint"))
                os.environ["EKYC_SCORING_KEY"] = credentials["primaryKey"]
        azure_boot = AzureBoot(
            azure_setup, lambda bundle: receive_azure_bundle(server, bundle, name=azure_boot.job),
            lambda release, key: activate_endpoint(server, release, key),
        ) if azure_setup else None
        if args.review_batch is not None:
            review = Review(args.review_batch, args.label_studio_url, args.label_studio_project, token,
                            personal=os.getenv("EKYC_LABEL_STUDIO_TOKEN_TYPE") == "personal", credentials=credentials)
        queue = ReviewQueue(*config) if all(config) else None
        intake = ReviewIntake(labeling_page, args.monitoring_db.parent / "review-intake",
                              args.label_studio_public_url or args.label_studio_url
                              ) if os.getenv("EKYC_REVIEW_INTAKE") == "1" else None
        live_review = None
        if args.live_review_project is not None:
            if queue is None:
                raise ValueError("Live review requires an allowlist.")
            live_review = LiveReview(labeling_page, args.label_studio_public_url or args.label_studio_url,
                                     args.review_dataset_root, args.review_audit_manifest)
            if live_review.audit.keys() & queue.allowlist.keys():
                raise ValueError("The review-only allowlist must be separate from training images.")
        monitoring = Monitoring(args.monitoring_db, 0.7 if args.monitoring_threshold is None
                                else args.monitoring_threshold)
    except (ImportError, OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        parser.error(str(exc))
    logging.basicConfig(level=logging.INFO)
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        server.cloud_origin = cloud_origin
        server.cloud_auth = cloud_auth
        server.cloud_public_demo = bool(cloud_origin) and os.getenv("EKYC_PUBLIC_DEMO") == "1"
        server.cloud_additional_origins = cloud_additional_origins
        server.local_score = None
        server.active_model = None
        server.model_error = ""
        server.model_lock = Lock()
        server.monitoring_threshold = args.monitoring_threshold
        server.runs = args.monitoring_db.parent
        server.azure_setup = azure_setup
        server.azure_boot = azure_boot
        server.review_queue = queue
        server.review_intake = intake
        server.live_review = live_review
        server.review = review
        server.review_auth = auth
        server.monitoring = monitoring
        server.label_studio_url = args.label_studio_public_url or args.label_studio_url
        server.labeling_page = labeling_page
        if args.model_bundle is not None:
            try:
                activate_bundle(server, args.model_bundle, source="local", name=args.model_bundle.name)
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                LOGGER.warning("Could not load configured model bundle: %s", exc)
                server.model_error = "Không nạp được bundle trong EKYC_MODEL_BUNDLE. Hãy chọn lại mô hình."
        LOGGER.info("Webapp listening on http://%s:%d", args.host, server.server_port)
        if server.azure_boot is not None:
            azure_setup.on_login = server.azure_boot.start
            server.azure_boot.start()
        if intake is not None:
            Thread(target=intake.run, args=(server.azure_boot,), daemon=True).start()
        server.serve_forever()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
