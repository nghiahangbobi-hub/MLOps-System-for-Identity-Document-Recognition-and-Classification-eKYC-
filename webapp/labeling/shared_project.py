"""Use a single Label Studio project for all eKYC tasks."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile


TITLE = "eKYC · Gán nhãn"


def projects(call):
    page = 1
    while True:
        result = call(f"/api/projects/?page={page}&page_size=100")
        yield from result["results"]
        if not result.get("next"):
            return
        page += 1


def tasks(call, project):
    page = 1
    while True:
        result = call(f"/api/tasks/?project={project}&fields=all&page_size=100&page={page}")
        yield from result["tasks"]
        if page * 100 >= result["total"]:
            return
        if not result["tasks"]:
            raise ValueError("Label Studio trả thiếu tác vụ.")
        page += 1


def task_keys(data):
    ids = [data.get("image_id"), data.get("source_image_id"), *data.get("image_ids", [])]
    keys = {("id", value) for value in ids if value}
    if data.get("event_id"):
        keys.add(("event", data["event_id"]))
    if data.get("image_sha256"):
        keys.add(("sha256", data["image_sha256"]))
    return keys | {("url", data["image"])}


def index_tasks(entries):
    indexed = {}
    for task in entries:
        for key in task_keys(task["data"]):
            if key in indexed and indexed[key] is not task:
                raise ValueError("Project Label Studio chung có tác vụ trùng.")
            indexed[key] = task
    return indexed


def find_task(indexed, data):
    matches = {indexed[key]["id"]: indexed[key] for key in task_keys(data) if key in indexed}
    if len(matches) > 1:
        raise ValueError("Ảnh khớp với nhiều tác vụ trong Label Studio.")
    return next(iter(matches.values()), None)


def merge_data(current, incoming, image_digest):
    if current["image"] != incoming["image"]:
        digest = current.get("image_sha256") or image_digest(current)
        if not digest or digest != incoming.get("image_sha256"):
            raise ValueError("Hai tác vụ dùng chung ID nhưng khác ảnh.")
    if current.get("event_id") and incoming.get("event_id") and current["event_id"] != incoming["event_id"]:
        raise ValueError("Hai tác vụ có mã băm ảnh khác nhau.")
    data = {**incoming, **current}
    for field in ("batches", "batch_ids"):
        values = set(current.get(field, [])) | set(incoming.get(field, []))
        if field == "batch_ids":
            values.update(row["batch_id"] for row in (current, incoming) if row.get("batch_id"))
        if values:
            data[field] = sorted(values)
    ids = {value for kind, value in task_keys(current) | task_keys(incoming) if kind == "id"}
    if len(ids) > 1:
        data["image_ids"] = sorted(ids)
    return data


def annotation_key(annotation):
    results = [json.dumps({key: value for key, value in row.items() if key != "id"}, sort_keys=True)
               for row in annotation.get("result", [])]
    return (bool(annotation.get("was_cancelled") or annotation.get("skipped")), tuple(sorted(results)))


def missing_annotations(incoming, current):
    keys = {annotation_key(annotation) for annotation in current}
    for annotation in incoming:
        key = annotation_key(annotation)
        if key not in keys:
            keys.add(key)
            author = annotation.get("completed_by")
            if isinstance(author, dict):
                author = author.get("id")
            result = {"result": annotation.get("result", []), "was_cancelled": key[0],
                      "ground_truth": annotation.get("ground_truth", False)}
            if isinstance(author, int):
                result["completed_by"] = author
            yield result


def merge_tasks(call, project, indexed, incoming, image_digest):
    pending = []
    for source in incoming:
        data = source["data"]
        current = find_task(indexed, data)
        digest = (current["data"].get("image_sha256") if current and current["data"]["image"] == data["image"]
                  else None) or image_digest(data)
        if digest:
            data = dict(data, image_sha256=digest)
            current = find_task(indexed, data)
        if current is None:
            current = {"id": -len(pending) - 1, "data": data,
                       "annotations": list(missing_annotations(source.get("annotations", []), []))}
            pending.append(current)
            indexed.update({key: current for key in task_keys(data)})
            continue
        merged = merge_data(current["data"], data, image_digest)
        if merged != current["data"]:
            if current["id"] > 0:
                call(f"/api/tasks/{current['id']}/", {"data": merged}, method="PATCH")
            current["data"] = merged
            indexed.update({key: current for key in task_keys(merged)})
        annotations = current.get("annotations", [])
        for annotation in missing_annotations(source.get("annotations", []), annotations):
            created = call(f"/api/tasks/{current['id']}/annotations/", annotation) if current["id"] > 0 else annotation
            if annotation_key(created) != annotation_key(annotation):
                raise RuntimeError("Label Studio chưa lưu đủ nhãn đã chuyển.")
            annotations.append(created)
    for offset in range(0, len(pending), 100):
        entries = [{"data": task["data"], "annotations": task["annotations"]} for task in pending[offset:offset + 100]]
        call(f"/api/projects/{project}/import", entries)
    return bool(pending)


def backup(directory, project, entries):
    directory.mkdir(mode=0o700, exist_ok=True)
    raw = json.dumps({"project": project, "tasks": entries}, ensure_ascii=False, sort_keys=True).encode()
    path = directory / f"project-{project['id']}-{sha256(raw).hexdigest()[:16]}.json"
    if path.exists():
        return
    with NamedTemporaryFile(dir=directory, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(raw)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
