"""GitHub Actions and local run history for the operations console."""

import json
import os
import re
from urllib.request import Request, urlopen

from .build import build_root


def github_repo():
    repo = os.getenv("EKYC_GITHUB_REPO")
    if repo and not re.fullmatch(r"[a-zA-Z0-9-]+/[a-zA-Z0-9_.-]+", repo):
        raise ValueError("Invalid GitHub repository")
    return repo


def github_runs():
    repo = github_repo()
    if not repo:
        return None
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "ekyc-monitoring"}
    token = os.getenv("GH_TOKEN") or os.getenv("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(f"https://api.github.com/repos/{repo}/actions/runs?per_page=30", headers=headers)
    with urlopen(request, timeout=10) as response:
        runs = json.load(response)["workflow_runs"]
    return [{
        "id": str(run["id"]), "title": run.get("name") or run.get("display_title"),
        "status": run["conclusion"] or run["status"],
        "active": run["status"] != "completed", "detail": run.get("head_branch"),
        "date": run.get("created_at"), "url": run["html_url"], "inline_log": False,
    } for run in runs]


def local_builds():
    return local_runs(build_root())


def local_runs(root):
    runs = [json.loads(path.read_text(encoding="utf-8"))
            for path in root.glob("*/status.json") if re.fullmatch("[a-f0-9]{32}", path.parent.name)]
    return sorted(runs, key=lambda run: run["date"], reverse=True)[:30]


def local_build_log(run):
    return local_run_log(build_root(), run, "build.log")


def local_run_log(root, run, filename):
    if not re.fullmatch("[a-f0-9]{32}", run):
        raise ValueError("Invalid run ID")
    folder = root / run
    metadata = json.loads((folder / "status.json").read_text(encoding="utf-8"))
    with (folder / filename).open("rb") as log:
        size = log.seek(0, os.SEEK_END)
        log.seek(max(0, size - 256 * 1024))
        content = log.read(256 * 1024).decode("utf-8", errors="replace")
    return {"content": content, "active": metadata["active"], "status": metadata["status"]}
