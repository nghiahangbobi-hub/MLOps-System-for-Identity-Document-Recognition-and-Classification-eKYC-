"""HTTP endpoints for scoring, feedback and model activation."""

from hashlib import sha256
import json
import logging
import os
from time import perf_counter

from data_pipeline.images import MAX_IMAGE_BYTES
from modeling.scoring_client import ScoringError, encode_image, score
from .models import activate_bundle, available_bundles, model_status

LOGGER = logging.getLogger("ekyc.webapp")


def model_snapshot(request, _route):
    request.reply_json(200, model_status(request.server))


def model_request(request, action):
    data = request.operator_json("X-EKYC-Model")
    if data is None:
        return
    if action not in {"catalog", "activate"}:
        request.reply(404, b'{"error":"Unknown model action."}')
        return
    try:
        bundles = available_bundles(request.server.runs)
        if action == "activate":
            bundle_id = data.get("id")
            if not isinstance(bundle_id, str) or bundle_id not in bundles:
                raise ValueError("Không tìm thấy bundle. Hãy làm mới danh sách rồi chọn lại.")
            activate_bundle(request.server, bundles[bundle_id], source="local",
                            name=bundle_id.split("/", 1)[1], bundle_id=bundle_id)
        result = model_status(request.server)
        if action == "catalog":
            result["bundles"] = list(bundles)
        request.reply_json(200, result)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        LOGGER.warning("Could not use local model: %s", exc)
        error = str(exc) if isinstance(exc, ValueError) else "Không đọc được bundle. Kiểm tra hai tệp của mô hình."
        request.reply_json(400, {"error": error})


def predict(request):
    request.prediction_start = perf_counter()
    request.prediction_confidence = None
    if request.headers.get_content_type() not in {"image/jpeg", "image/png"}:
        request.reply(415, b'{"error":"Choose a JPEG or PNG image."}')
        return
    image = request.read_payload(MAX_IMAGE_BYTES, b'{"error":"Choose an image between 1 byte and 8 MiB."}')
    if image is None:
        return
    queue = request.server.review_queue
    headers = {}
    try:
        body = encode_image(image)
        local_score = getattr(request.server, "local_score", None)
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
        request.prediction_confidence = result.get("confidence")
        status = 200
        if result["needs_review"] and (intake := request.server.review_intake):
            headers["X-EKYC-Intake-Token"] = intake.receipt(image, result)
        if queue is not None:
            review_status, token = queue.record_prediction(image, result)
            if live := getattr(request.server, "live_review", None):
                event_id = sha256(image).hexdigest()
                if result["needs_review"] and (event_id in queue.allowlist or event_id in live.audit):
                    review_url = send_live_review(request, event_id, queue)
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
        queue_failure(request)
        return
    LOGGER.info("predict status=%d duration_ms=%.1f", status, (perf_counter() - request.prediction_start) * 1000)
    request.reply_json(status, result, headers=headers)


def review_intake(request):
    if not request.local_operator_request("X-EKYC-Review-Intake", allow_body=True):
        return
    intake = request.server.review_intake
    if intake is None:
        request.reply_json(404, {"error": "Chưa bật gửi ảnh mô phỏng cần duyệt."})
        return
    mime = request.headers.get_content_type()
    if mime not in {"image/jpeg", "image/png"}:
        request.reply_json(415, {"error": "Chọn ảnh JPEG hoặc PNG."})
        return
    image = request.read_payload(MAX_IMAGE_BYTES, b'{"error":"Choose an image between 1 byte and 8 MiB."}')
    if image is None:
        return
    try:
        file = intake.accept(request.headers.get("X-EKYC-Intake-Token", ""), image, mime)
    except PermissionError as exc:
        request.reply_json(403, {"error": str(exc)})
        return
    except ValueError as exc:
        request.reply_json(400, {"error": str(exc)})
        return
    except OSError:
        queue_failure(request)
        return
    try:
        url = intake.send(file)
    except (OSError, RuntimeError, KeyError, TypeError, ValueError) as exc:
        LOGGER.warning("Review intake is queued (%s)", type(exc).__name__)
        request.reply_json(202, {"status": "queued"})
    else:
        request.reply_json(200, {"status": "label_studio", "review_url": url})


def report(request):
    queue = request.server.review_queue
    if queue is None:
        request.reply(404, b'{"error":"Unknown route."}')
        return
    if request.headers.get_content_type() != "application/json":
        request.reply(415, b'{"error":"Expected a JSON report."}')
        return
    body = request.read_payload(4096, b'{"error":"Report body exceeds the size limit."}')
    if body is None:
        return
    try:
        report = json.loads(body)
        if not isinstance(report, dict) or set(report) != {"token"} or not isinstance(report["token"], str):
            raise ValueError("Expected a token")
    except (ValueError, RecursionError):
        request.reply(400, b'{"error":"Expected one report token."}')
        return
    receipt = queue.open_receipt(report["token"])
    if receipt is None or receipt[0] not in queue.allowlist:
        request.reply(403, b'{"error":"Report token is invalid. Score the image again."}')
        return
    digest, prediction = receipt
    try:
        queue.enqueue(digest, prediction, "reported_incorrect")
    except OSError:
        queue_failure(request)
        return
    result = {"event_id": digest, "status": "queued"}
    if getattr(request.server, "live_review", None):
        result["review_url"] = send_live_review(request, digest, queue)
    request.reply_json(200, result)


def send_live_review(request, digest, queue):
    try:
        return request.server.live_review.send(digest, queue.allowlist)
    except (OSError, ValueError, KeyError, TypeError):
        LOGGER.warning("Could not dispatch allowlisted image to Label Studio")
        return None


def queue_failure(request):
    LOGGER.warning("review_queue status=503")
    request.reply(503, b'{"error":"Review queue is unavailable. Retry the request."}')
