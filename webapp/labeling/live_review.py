"""Send allowlisted mock images directly to a Label Studio review project."""

from urllib.parse import quote

from . import shared_project
from .review_queue import load_allowlist


class LiveReview:
    def __init__(self, page, public_base, root, audit_manifest=None):
        self.page = page
        self.public_base = public_base.rstrip("/")
        self.root = root.resolve(strict=True)
        self.audit = load_allowlist(audit_manifest, root) if audit_manifest else {}

    def send(self, event_id, training_sources):
        source = self.audit.get(event_id) or training_sources.get(event_id)
        if source is None:
            return None
        media = quote(source.path.relative_to(self.root).as_posix())
        data = {"event_id": event_id, "source_image_id": source.image_id,
                "review_only": event_id in self.audit, "batches": ["needs-review"],
                "image": f"/data/local-files/?d={media}"}
        with self.page.lock:
            project = self.page.project()
            call = self.page.call
            indexed = shared_project.index_tasks(shared_project.tasks(call, project))
            entry = [{"data": data}]
            self.page.ensure_media(project, entry)
            if shared_project.merge_tasks(call, project, indexed, entry, self.page.image_digest):
                indexed = shared_project.index_tasks(shared_project.tasks(call, project))
            task = shared_project.find_task(indexed, data)
            if task is None:
                raise ValueError("Label Studio chưa lưu tác vụ cần duyệt.")
            return f"{self.public_base}/projects/{project}/data?task={int(task['id'])}"
