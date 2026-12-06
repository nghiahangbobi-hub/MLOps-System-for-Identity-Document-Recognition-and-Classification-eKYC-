"""HTTP endpoints for labeling and reviewer workflows."""

from base64 import b64decode
from binascii import Error as Base64Error
from hmac import compare_digest
import json
import logging
from urllib.error import HTTPError

from . import reviewed_training
from .review import ReviewConflict

LOGGER = logging.getLogger("ekyc.webapp")


def review_request(request, path, *, write=False):
    review = getattr(request.server, "review", None)
    if review is None:
        status = 503
        error = "Chưa cấu hình lô duyệt và dự án Label Studio."
    else:
        try:
            review = authenticate_reviewer(request, review)
        except HTTPError as exc:
            if exc.code in (403, 404):
                request.reply(403, b'{"error":"Label Studio denied access to this review project."}')
                return
            if exc.code != 401:
                request.reply(502, b'{"error":"Label Studio login unavailable."}')
                return
            review = None
        except (OSError, RuntimeError):
            request.reply(502, b'{"error":"Label Studio login unavailable."}')
            return
        if review is None:
            request.reply(401, b'{"error":"Reviewer login required."}', headers={
                "WWW-Authenticate": 'Basic realm="eKYC Label Studio", charset="UTF-8"'
            })
            return

        try:
            if path == "/review" and not write:
                request.page(path)
                return
            if path == "/api/review/tasks":
                if write:
                    if (request.headers.get_content_type() != "application/json"
                            or request.headers.get("X-EKYC-Review") != "1"):
                        request.reply(415, b'{"error":"Expected a review request."}')
                        return
                    body = request.read_payload(4096, b'{"error":"Review exceeds the size limit."}')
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
                request.reply_json(200, result)
                return
            if path.startswith("/api/review/image/") and not write:
                event_id = path.rsplit("/", 1)[-1]
                if event_id in review.events:
                    image, mime = review.image(event_id)
                    request.reply(200, image, mime)
                    return
            status, error = 404, "Không tìm thấy tác vụ."
        except ReviewConflict as exc:
            status, error = 409, str(exc)
        except (ValueError, RecursionError) as exc:
            status, error = (400, str(exc)) if write else (502, "Dữ liệu Label Studio không hợp lệ.")
        except (OSError, KeyError, TypeError):
            status, error = 502, "Không đọc hoặc lưu được tác vụ trên Label Studio. Có thể thử lại."
    request.reply_json(status, {"error": error})


def authenticate_reviewer(request, review):
    authorization = request.headers.get("Authorization", "")
    if request.server.review_auth is not None:
        return review if compare_digest(authorization.encode(), request.server.review_auth) else None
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


def label_request(request, action):
    data = request.operator_json("X-EKYC-Label")
    if data is None:
        return
    page = request.server.labeling_page
    try:
        with page.lock:
            if action in {"intake-status", "intake-train"}:
                intake = request.server.review_intake
                if intake is None:
                    raise ValueError("Chưa bật tiếp nhận ảnh cần duyệt.")
                if action == "intake-status":
                    result = intake.status()
                else:
                    if data.get("confirmed") is not True:
                        raise ValueError("Hãy phê duyệt nhãn trước khi gửi job huấn luyện lại.")
                    result = intake.sync(request.server.azure_boot, approved=True)
            elif action == "batches":
                result = page.batches()
            elif action == "project":
                result = {"url": f"{request.server.label_studio_url.rstrip('/')}/projects/{page.project()}/data"}
            elif action == "coverage":
                result = {"missing": reviewed_training.initial_coverage(page.dataset, page.initial_reviews())}
            elif action == "train":
                if data.get("confirmed") is not True:
                    raise ValueError("Hãy phê duyệt dữ liệu trước khi gửi job.")
                result = reviewed_training.enqueue(
                    request.server.azure_setup, request.server.azure_boot, page, data["batch"])
            elif action in {"tasks", "image", "save", "export"}:
                result = label_task_action(request, page, action, data)
                if result is None:
                    return
            else:
                request.reply(404, b'{"error":"Unknown labeling action."}')
                return
            request.reply_json(200, result)
    except (KeyError, TypeError, ValueError, RecursionError) as exc:
        request.reply_json(400, {"error": str(exc)})
    except (OSError, RuntimeError) as exc:
        LOGGER.warning("Label Studio request failed (%s)", type(exc).__name__)
        request.reply_json(502, {"error": "Không kết nối được Label Studio. Kiểm tra dịch vụ review và thử lại."})


def label_task_action(request, page, action, data):
    tasks = page.tasks(data["batch"])
    if action == "tasks":
        return page.task_status(tasks)
    if action == "export":
        return list(tasks.values())
    task = tasks[data["image_id"]]
    if action == "image":
        request.reply(200, *page.image(task))
        return None
    page.save(task, data["label"], data.get("quality"))
    return {"saved": True}
