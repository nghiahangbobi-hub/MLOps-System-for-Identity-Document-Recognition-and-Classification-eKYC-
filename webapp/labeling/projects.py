"""Manage eKYC labeling batches in one Label Studio project."""

import hashlib
import json
from pathlib import Path, PurePosixPath
import secrets
from tempfile import NamedTemporaryFile
from threading import RLock
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

from data_pipeline.manifest import LABELS, QUALITY_LABELS
from labeling.hitl import OUTSIDE, completed_corrections
from labeling.label_studio import make_tasks
from . import shared_project
from .studio import Studio


BATCHES = {
    "initial": ("Gán nhãn ban đầu", "labeling/tasks-initial.json"),
    "initial-supplement": ("Bổ sung nhãn 5 GB", "labeling/tasks-initial-supplement.json"),
    "glare": ("Ảnh lóa để bổ sung train", "labeling/glare-review/tasks-glare.json"),
    "glare-midv5gb": ("Ảnh lóa để bổ sung train (bộ 5 GB)", "labeling/glare-review/tasks-midv5gb.json"),
}
RETRAIN_BATCHES = {"glare", "glare-midv5gb"}


class LabelingPage:
    def __init__(self, base, runs, dataset, *, project_id=None, legacy_project=None, credentials=None):
        self.base = base.rstrip("/")
        self.account = runs / "label-studio-account.json"
        self.dataset = dataset.resolve()
        self.studio = None
        self.project_id = project_id
        self.legacy_project = legacy_project
        self.credentials = credentials
        self.shared_id = None
        self.lock = RLock()

    def batches(self):
        titles = {"initial": "Giai đoạn 1 · Gán nhãn ban đầu (5 GB)",
                  "initial-supplement": "Giai đoạn 1 · Bổ sung nhãn cho bộ 5 GB",
                  "glare": "Ảnh lóa để bổ sung train (bộ Azure cũ)"}
        return [{"id": key, "title": titles.get(key, title)} for key, (title, relative) in BATCHES.items()
                if (self.dataset / relative).is_file()
                or key == "initial" and (self.dataset / "MIDV2020_sample_5GB" / "manifest.csv").is_file()]

    @staticmethod
    def task_status(tasks):
        return [{"id": image_id, "reviewed": len({labels for _, labels in completed_corrections(
                    task.get("annotations", []))}) == 1}
                for image_id, task in tasks.items()]

    def batch_file(self, key, relative):
        path = self.dataset / relative
        if key != "initial" or path.is_file():
            return path
        root = self.dataset / "MIDV2020_sample_5GB"
        manifest = root / "manifest.csv"
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
        folder = self.account.parent / "labeling"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"initial-{digest}.json"
        if not path.is_file():
            try:
                make_tasks(manifest, root, self.dataset, path, per_group=3)
            except FileExistsError:
                pass
        return path

    def initial_reviews(self, *, require_complete=False):
        tasks = self.tasks("initial")
        if require_complete and not all(task["reviewed"] for task in self.task_status(tasks)):
            raise ValueError("Hãy hoàn tất lô gán nhãn ban đầu trước.")
        if (self.dataset / BATCHES["initial-supplement"][1]).is_file():
            extra = self.tasks("initial-supplement")
            tasks.update(extra)
        return list(tasks.values())

    def call(self, route, data=None, *, method=None):
        if self.studio is None:
            self.studio = self.connect()
        try:
            _, raw = self.studio.request(route, data, method=method)
            return json.loads(raw) if raw else None
        except HTTPError as exc:
            if exc.code in (401, 403):
                self.studio = None
            raise

    def connect(self):
        if self.credentials is not None:
            email, password = self.credentials
            studio = Studio(self.base)
            studio.submit_form("/user/login/", {"email": email, "password": password})
            studio.request("/api/current-user/whoami")
            return studio
        if self.account.is_file():
            credentials = json.loads(self.account.read_text(encoding="utf-8"))
        else:
            credentials = {"email": f"ekyc-{secrets.token_hex(8)}@example.invalid",
                           "password": secrets.token_urlsafe(32)}
            self.account.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile("w", encoding="utf-8", dir=self.account.parent, delete=False) as file:
                temporary = Path(file.name)
                json.dump(credentials, file)
            try:
                temporary.replace(self.account)
            finally:
                temporary.unlink(missing_ok=True)
        studio = Studio(self.base)
        studio.submit_form("/user/login/", credentials)
        try:
            json.loads(studio.request("/api/current-user/whoami")[1])
        except (HTTPError, json.JSONDecodeError):
            studio.submit_form("/user/signup/", credentials)
            json.loads(studio.request("/api/current-user/whoami")[1])
        return studio

    def project(self):
        with self.lock:
            if self.shared_id is not None:
                return self.shared_id
            projects = list(shared_project.projects(self.call))
            shared = self.project_id or next(
                (project["id"] for project in projects if project["title"] == shared_project.TITLE), None)
            if shared is None:
                config = Path(__file__).resolve().parents[2] / "labeling" / "quality.xml"
                shared = self.call("/api/projects/", {
                    "title": shared_project.TITLE, "label_config": config.read_text(encoding="utf-8"),
                })["id"]

            for project in projects:
                title = project["title"]
                legacy_batch = next((key for key, (name, _) in BATCHES.items()
                                     if title.startswith(f"eKYC · {name} · ")), None)
                if (project["id"] == shared or title.startswith("eKYC · Đã gộp ·")
                        or not (legacy_batch or project["id"] == self.legacy_project)):
                    continue
                entries = list(shared_project.tasks(self.call, project["id"]))
                shared_project.backup(self.account.parent / "label-studio-backup", project, entries)
                if legacy_batch:
                    entries = [dict(task, data=dict(task["data"], batches=[legacy_batch])) for task in entries]
                self.ensure_media(shared, entries)
                indexed = shared_project.index_tasks(shared_project.tasks(self.call, shared))
                shared_project.merge_tasks(self.call, shared, indexed, entries, self.image_digest)
                indexed = shared_project.index_tasks(shared_project.tasks(self.call, shared))
                for source in entries:
                    restored = shared_project.find_task(indexed, source["data"])
                    if restored is None or list(shared_project.missing_annotations(
                            source.get("annotations", []), restored.get("annotations", []))):
                        raise RuntimeError("Chưa đối chiếu được tác vụ hoặc nhãn đã chuyển.")
                self.call(f"/api/projects/{project['id']}/",
                          {"title": f"eKYC · Đã gộp · #{project['id']}"}, method="PATCH")
            self.shared_id = shared
            return shared

    def tasks(self, key):
        if not isinstance(key, str) or key not in BATCHES:
            raise ValueError("Chọn một lô gán nhãn hợp lệ.")
        _, relative = BATCHES[key]
        entries = json.loads(self.batch_file(key, relative).read_bytes())
        expected = {task["data"]["image_id"]: task for task in entries}
        if not expected or len(expected) != len(entries):
            raise ValueError("Danh sách ảnh trống hoặc chứa ID trùng.")
        project = self.project()
        indexed = shared_project.index_tasks(shared_project.tasks(self.call, project))
        incoming = [{"data": dict(task["data"], batches=[key])} for task in entries]
        self.ensure_media(project, incoming)
        if shared_project.merge_tasks(self.call, project, indexed, incoming, self.image_digest):
            indexed = shared_project.index_tasks(shared_project.tasks(self.call, project))
        tasks = {}
        for image_id, source in expected.items():
            data = source["data"]
            task = shared_project.find_task(indexed, data)
            if task is None:
                raise ValueError("Danh sách Label Studio chưa đầy đủ.")
            tasks[image_id] = dict(task, data={**task["data"], **data})
        return tasks

    def image_digest(self, data):
        if not data["image"].startswith("/data/local-files/"):
            return data.get("event_id")
        try:
            return hashlib.sha256(self.image({"data": data})[0]).hexdigest()
        except FileNotFoundError:
            return data.get("event_id")

    def ensure_media(self, project, entries):
        directories = set()
        for task in entries:
            url = urlsplit(task["data"]["image"])
            if not url.scheme and not url.netloc and url.path == "/data/local-files/":
                parts = PurePosixPath(parse_qs(url.query)["d"][0]).parts
                if len(parts) < 2 or ".." in parts or parts[0] == "/":
                    raise ValueError("Ảnh Label Studio phải nằm trong thư mục con của media.")
                directories.add(f"/label-studio/media/{parts[0]}")
        if not directories:
            return
        current = {row["path"] for row in self.call(f"/api/storages/localfiles/?project={project}")}
        for path in sorted(directories - current):
            self.call("/api/storages/localfiles/", {"project": project, "path": path,
                      "title": Path(path).name, "use_blob_urls": False, "synchronizable": False})

    def image(self, task):
        route = urlsplit(task["data"]["image"])
        if route.path != "/data/local-files/" or route.netloc or route.scheme:
            raise ValueError("Nguồn ảnh không hợp lệ.")
        path = (self.dataset / parse_qs(route.query)["d"][0]).resolve(strict=True)
        if not path.is_relative_to(self.dataset) or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            raise ValueError("Nguồn ảnh không hợp lệ.")
        return path.read_bytes(), "image/png" if path.suffix.lower() == ".png" else "image/jpeg"

    def save(self, task, label, quality):
        if not ((label in LABELS and quality in QUALITY_LABELS) or (label == OUTSIDE and quality is None)):
            raise ValueError("Chọn loại giấy tờ và chất lượng phù hợp.")
        route = f"/api/tasks/{int(task['id'])}/annotations/"
        previous = list(completed_corrections(self.call(route)))
        if previous:
            if any(choices != (label, quality) for _, choices in previous):
                raise ValueError("Ảnh đã được gán nhãn khác. Mở dự án Label Studio nếu cần sửa.")
            return
        results = [{"from_name": name, "to_name": "image", "type": "choices", "value": {"choices": [value]}}
                   for name, value in (("document_type", label), ("quality", quality)) if value is not None]
        self.call(route, {"result": results})
