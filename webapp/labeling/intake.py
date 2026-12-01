"""Send newly scored mock images to the shared project and publish human labels."""

from hashlib import sha256
from io import BytesIO
import logging
from os import replace
from pathlib import Path
import re
import secrets
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.parse import unquote, urlsplit

from PIL import Image

from labeling.hitl import OUTSIDE, completed_corrections
from . import shared_project
from .review_queue import read_receipt, sign_receipt
from .reviewed_training import publish_intake


LOGGER = logging.getLogger("ekyc.webapp")
FILE = re.compile(r"([0-9a-f]{64})\.(jpg|png)")
MIME = {"jpg": "image/jpeg", "png": "image/png"}


class ReviewIntake:
    def __init__(self, page, root, public_base):
        self.page = page
        self.root = root
        self.public_base = public_base.rstrip("/")
        self.key = secrets.token_bytes(32)
        self.checked = None

    def receipt(self, image, prediction):
        return sign_receipt(self.key, sha256(image).hexdigest(), prediction)

    def accept(self, token, image, mime):
        receipt = read_receipt(self.key, token)
        digest = sha256(image).hexdigest()
        if not receipt or receipt[0] != digest or not receipt[1]["needs_review"]:
            raise PermissionError("Hãy kiểm tra lại đúng ảnh cần duyệt rồi gửi.")
        suffix = "png" if mime == "image/png" else "jpg"
        try:
            with Image.open(BytesIO(image), formats=["PNG" if suffix == "png" else "JPEG"]) as decoded:
                if decoded.width * decoded.height > 25_000_000:
                    raise ValueError("Ảnh vượt quá 25 megapixel.")
                decoded.load()
        except (Image.DecompressionBombError, OSError, SyntaxError) as exc:
            raise ValueError("Chọn ảnh JPEG hoặc PNG đọc được.") from exc
        self.root.mkdir(mode=0o700, exist_ok=True)
        destination = self.root / f"{digest}.{suffix}"
        with NamedTemporaryFile(dir=self.root, delete=False) as draft:
            file = Path(draft.name)
            try:
                draft.write(image)
                draft.close()
                replace(file, destination)
            finally:
                file.unlink(missing_ok=True)
        return destination

    def uploaded(self, tasks):
        return {match[1]: task for task in tasks
                if (path := unquote(urlsplit(task["data"]["image"]).path)).startswith("/data/upload/")
                and (match := re.search(r"(?:/|-)([0-9a-f]{64})\.(jpg|png)$", path))}

    def dispatch(self, image, project, tasks, uploaded):
        digest, suffix = image.stem, image.suffix[1:]
        task = uploaded.get(digest)
        if task is None:
            for existing in tasks:
                if existing["data"].get("image_sha256") == digest:
                    return existing
            response = self.page.studio.upload(f"/api/projects/{project}/import?return_task_ids=true",
                                               image.name, MIME[suffix], image.read_bytes())
            task_id, = response["task_ids"]
            task = self.page.call(f"/api/tasks/{task_id}/")
        data = task["data"]
        if data.get("event_id") != digest:
            data = dict(data, event_id=digest, image_sha256=digest, batches=["needs-review"])
            self.page.call(f"/api/tasks/{task['id']}/", {"data": data}, method="PATCH")
            task["data"] = data
        return task

    def send(self, image):
        with self.page.lock:
            project = self.page.project()
            tasks = list(shared_project.tasks(self.page.call, project))
            task = self.dispatch(image, project, tasks, self.uploaded(tasks))
        return f"{self.public_base}/projects/{project}/data?task={int(task['id'])}"

    def sync(self, boot):
        images = sorted(path for path in self.root.glob("*") if FILE.fullmatch(path.name))
        if not images:
            return
        candidates = {}
        with self.page.lock:
            project = self.page.project()
            tasks = list(shared_project.tasks(self.page.call, project))
            uploaded = self.uploaded(tasks)
            for image in images:
                task = uploaded.get(image.stem)
                if task is None or task["data"].get("event_id") != image.stem:
                    self.dispatch(image, project, tasks, uploaded)
                    continue
                try:
                    labels = {choices for _, choices in completed_corrections(task.get("annotations", []))}
                except ValueError:
                    continue
                if len(labels) == 1:
                    label, quality = labels.pop()
                    if label != OUTSIDE:
                        candidates[image.stem] = (image, label, quality)
        if not candidates or boot is None:
            return
        state = boot.snapshot()
        config = state["resources"]
        if (not config or config["mode"] != "folder"
                or state["state"] not in {"configured", "ready", "failed", "publication_failed"}):
            return
        check = (config["subscription"], config["group"], config["workspace"], config["manifest"], candidates)
        if check == self.checked or boot.setup.login_status()["state"] != "connected":
            return

        def publish():
            with boot.setup.operation_lock:
                publish_intake(boot.setup, boot, config, candidates)
                self.checked = check

        boot.publish_reviewed(publish)

    def run(self, boot):
        while True:
            try:
                self.sync(boot)
            except (OSError, RuntimeError, KeyError, TypeError, ValueError) as exc:
                LOGGER.warning("Review intake will retry (%s)", type(exc).__name__)
            sleep(60)
