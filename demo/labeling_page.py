"""Manage local quality-labeling projects through Label Studio."""

import hashlib
import json
from pathlib import Path
import secrets
from tempfile import NamedTemporaryFile
from threading import Lock
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

from data_pipeline.manifest import LABELS, QUALITY_LABELS
from labeling.hitl import OUTSIDE, completed_corrections
from labeling.label_studio import make_tasks
from labeling.studio import Studio


BATCHES = {
    "initial": ("Gán nhãn ban đầu", "labeling/tasks-initial.json"),
    "initial-supplement": ("Bổ sung nhãn 5 GB", "labeling/tasks-initial-supplement.json"),
    "glare": ("Ảnh lóa để bổ sung train", "labeling/glare-review/tasks-glare.json"),
    "glare-midv5gb": ("Ảnh lóa để bổ sung train (bộ 5 GB)", "labeling/glare-review/tasks-midv5gb.json"),
}
RETRAIN_BATCHES = {"glare", "glare-midv5gb"}


class LabelingPage:
    def __init__(self, base, runs, dataset):
        self.base = base.rstrip("/")
        self.account = runs / "label-studio-account.json"
        self.dataset = dataset.resolve()
        self.studio = None
        self.projects = {}
        self.lock = Lock()

    def batches(self):
        titles = {"initial": "Giai đoạn 1 · Gán nhãn ban đầu (5 GB)",
                  "initial-supplement": "Giai đoạn 1 · Bổ sung nhãn cho bộ 5 GB",
                  "glare": "Ảnh lóa để bổ sung train (bộ Azure cũ)"}
        return [{"id": key, "title": titles.get(key, title)} for key, (title, relative) in BATCHES.items()
                if (self.dataset / relative).is_file()
                or key == "initial" and (self.dataset / "MIDV2020_sample_5GB" / "manifest.csv").is_file()]

    @staticmethod
    def task_status(tasks):
        return [{"id": image_id, "reviewed": any(completed_corrections(task.get("annotations", [])))}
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
        if require_complete and not all(any(completed_corrections(task.get("annotations", [])))
                                        for task in tasks.values()):
            raise ValueError("Hãy hoàn tất lô gán nhãn ban đầu trước.")
        if (self.dataset / BATCHES["initial-supplement"][1]).is_file():
            extra = self.tasks("initial-supplement")
            if tasks.keys() & extra.keys():
                raise ValueError("Các lô ban đầu chứa ảnh trùng.")
            tasks.update(extra)
        return list(tasks.values())

    def call(self, route, data=None):
        if self.studio is None:
            self.studio = self.connect()
        try:
            _, raw = self.studio.request(route, data)
            return json.loads(raw) if raw else None
        except HTTPError as exc:
            if exc.code in (401, 403):
                self.studio = None
            raise

    def connect(self):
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
        studio.request("/user/login/")
        studio.request("/user/login/", credentials, form=True)
        try:
            json.loads(studio.request("/api/current-user/whoami")[1])
        except (HTTPError, json.JSONDecodeError):
            studio.request("/user/signup/")
            studio.request("/user/signup/", credentials, form=True)
            json.loads(studio.request("/api/current-user/whoami")[1])
        return studio

    def tasks(self, key):
        if not isinstance(key, str) or key not in BATCHES:
            raise ValueError("Chọn một lô gán nhãn hợp lệ.")
        title, relative = BATCHES[key]
        raw = self.batch_file(key, relative).read_bytes()
        entries = json.loads(raw)
        expected = {task["data"]["image_id"]: task for task in entries}
        if not expected or len(expected) != len(entries):
            raise ValueError("Danh sách ảnh trống hoặc chứa ID trùng.")
        project_title = f"eKYC · {title} · {hashlib.sha256(raw).hexdigest()[:12]}"
        project = self.projects.get(project_title)
        if project is None:
            page = 1
            while True:
                response = self.call(f"/api/projects/?page={page}&page_size=100")
                match = next((item for item in response["results"] if item["title"] == project_title), None)
                if match:
                    project = match["id"]
                    break
                if not response.get("next"):
                    config = Path(__file__).resolve().parents[1] / "labeling" / "quality.xml"
                    project = self.call("/api/projects/", {
                        "title": project_title, "label_config": config.read_text(encoding="utf-8"),
                    })["id"]
                    break
                page += 1
            self.projects[project_title] = project
        tasks = self.project_tasks(project, expected)
        if missing := [task for image_id, task in expected.items() if image_id not in tasks]:
            self.call(f"/api/projects/{project}/import", missing)
            tasks = self.project_tasks(project, expected)
        if tasks.keys() != expected.keys():
            raise ValueError("Danh sách Label Studio chưa đầy đủ.")
        return tasks

    def project_tasks(self, project, expected):
        tasks = {}
        page = 1
        while True:
            result = self.call(f"/api/tasks/?project={project}&fields=all&page_size=100&page={page}")
            for task in result["tasks"]:
                data = task["data"]
                image_id = data.get("image_id")
                if image_id not in expected or image_id in tasks or data != expected[image_id]["data"]:
                    raise ValueError("Tác vụ Label Studio không khớp lô ảnh.")
                tasks[image_id] = task
            if page * 100 >= result["total"]:
                return tasks
            page += 1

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
