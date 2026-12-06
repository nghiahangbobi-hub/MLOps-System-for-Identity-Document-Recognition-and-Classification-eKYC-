"""Azure CLI session, workspace discovery, and model downloads."""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock, Thread, Timer
from time import monotonic
from uuid import UUID


NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,89}")
DEVICE_CODE = re.compile(r"enter the code\s+([A-Z0-9-]{6,20})\b", re.IGNORECASE)


class AzureSetup:
    def __init__(self, cli, runs):
        self.cli = cli
        self.root = runs / "azure-models"
        if config_dir := os.getenv("EKYC_AZURE_WIZARD_CONFIG"):
            session_path = Path(config_dir)
            session_path.mkdir(mode=0o700, parents=True, exist_ok=True)
        else:
            self.session = TemporaryDirectory(prefix="ekyc-azure-login-")
            session_path = Path(self.session.name)
        self.env = dict(os.environ, AZURE_CONFIG_DIR=str(session_path),
                        AZURE_CORE_COLLECT_TELEMETRY="false", AZURE_CORE_LOGIN_EXPERIENCE_V2="off")
        self.login_lock = Lock()
        self.operation_lock = Lock()
        self.login = {"state": "idle"}
        self.session_checked_at = float("-inf")
        self.on_login = None

    def command(self, *args, timeout=40, output=True):
        try:
            result = subprocess.run([self.cli, *args, "--only-show-errors", "-o", "json" if output else "none"],
                                    env=self.env, capture_output=True, text=True, encoding="utf-8",
                                    errors="replace", timeout=timeout, check=True)
            return json.loads(result.stdout) if output and result.stdout.strip() else None
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            raise RuntimeError("Lệnh Azure chưa thành công. Kiểm tra đăng nhập, quyền và tài nguyên đã chọn.") from exc

    def login_status(self):
        with self.login_lock:
            self.refresh_session()
            return self.login.copy()

    def refresh_session(self):
        if self.login["state"] == "pending" or monotonic() - self.session_checked_at < 60:
            return
        try:
            self.command("account", "get-access-token", "--query", "expiresOn", timeout=15)
        except RuntimeError:
            if self.login["state"] != "failed":
                self.login = {"state": "idle"}
        else:
            self.login = {"state": "connected"}
        self.session_checked_at = monotonic()

    def start_login(self):
        with self.login_lock:
            self.refresh_session()
            if self.login["state"] in ("pending", "connected"):
                return self.login.copy()
            if client := os.getenv("EKYC_AZURE_MANAGED_IDENTITY_CLIENT_ID"):
                self.command("login", "--identity", "--client-id", str(UUID(client)), timeout=60)
                self.login = {"state": "connected"}
                self.session_checked_at = monotonic()
                return self.login.copy()
            process = subprocess.Popen([self.cli, "login", "--use-device-code", "-o", "none"],
                                       env=self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL,
                                       text=True, encoding="utf-8", errors="replace")
            self.login = {"state": "pending"}
            Thread(target=self.finish_login, args=(process,), daemon=True).start()
            return self.login.copy()

    def finish_login(self, process):
        timer = Timer(900, process.kill)
        timer.daemon = True
        timer.start()
        try:
            with process.stdout:
                for line in process.stdout:
                    if match := DEVICE_CODE.search(line):
                        with self.login_lock:
                            self.login["code"] = match[1]
            success = process.wait() == 0
        finally:
            timer.cancel()
        with self.login_lock:
            self.login = {"state": "connected" if success else "failed"}
            self.session_checked_at = monotonic()
        if success and self.on_login is not None:
            self.on_login()

    def logout(self):
        if os.getenv("EKYC_AZURE_MANAGED_IDENTITY_CLIENT_ID"):
            raise ValueError("Bản cloud dùng Managed Identity của máy chủ, không có phiên đăng nhập cá nhân để đăng xuất.")
        with self.login_lock:
            if self.login["state"] == "pending":
                raise ValueError("Hãy hoàn tất hoặc chờ phiên đăng nhập đang mở hết hạn.")
            self.command("logout", timeout=20)
            self.login = {"state": "idle"}
            self.session_checked_at = monotonic()
            return self.login.copy()

    def subscriptions(self):
        return [{"id": item["id"], "name": item["name"]}
                for item in self.command("account", "list") if item.get("state") == "Enabled"]

    @staticmethod
    def subscription(data):
        return str(UUID(data["subscription"]))

    @staticmethod
    def name(data, field):
        value = data[field]
        if not isinstance(value, str) or not NAME.fullmatch(value):
            raise ValueError(f"Tên Azure không hợp lệ ({field}).")
        return value

    def workspaces(self, data):
        group = ("--resource-group", os.environ["AZ_RESOURCE_GROUP"]) if os.getenv(
            "EKYC_AZURE_MANAGED_IDENTITY_CLIENT_ID") else ()
        return [{"name": item["name"], "group": item["id"].split("/")[4]}
                for item in self.command("ml", "workspace", "list", "--subscription", self.subscription(data), *group)]

    def catalog(self):
        return [
            {**subscription, "workspaces": self.workspaces({"subscription": subscription["id"]})}
            for subscription in self.subscriptions()
        ]

    def resource_groups(self, data):
        groups = self.command("group", "list", "--subscription", self.subscription(data))
        return [group["name"] for group in groups]

    def locations(self, data):
        subscription = self.subscription(data)
        path = f"/subscriptions/{subscription}/locations?api-version=2022-12-01"
        result = self.command("rest", "--method", "get", "--url", path, "--subscription", subscription)
        return [{"name": item["name"], "label": item["displayName"]}
                for item in result["value"]
                if item.get("metadata", {}).get("regionType") == "Physical"]

    def scope(self, data):
        return ("--subscription", self.subscription(data), "--resource-group", self.name(data, "group"),
                "--workspace-name", self.name(data, "workspace"))

    def select_workspace(self, data):
        selection = dict(subscription=self.subscription(data), group=self.name(data, "group"),
                         workspace=self.name(data, "workspace"))
        self.root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.root) as directory:
            pending = Path(directory) / "workspace.json"
            pending.write_text(json.dumps(selection), encoding="utf-8")
            pending.replace(self.root / "workspace.json")
        return selection

    def selected_workspace(self):
        path = self.root / "workspace.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def forget_group(self, subscription, group):
        selected = self.selected_workspace()
        if selected and selected["subscription"] == subscription and selected["group"].casefold() == group.casefold():
            (self.root / "workspace.json").unlink(missing_ok=True)

    def completed_jobs(self, scope):
        rows = self.command("ml", "job", "list", *scope, "--include-archived", "--max-results", "100")
        completed = [row for row in rows if row.get("status") == "Completed"]
        completed.sort(key=lambda row: (row.get("creation_context") or {}).get("created_at") or "", reverse=True)
        return [row["name"] for row in completed]

    def create_workspace(self, data):
        if data.get("confirmed") is not True:
            raise ValueError("Hãy xác nhận trước khi tạo tài nguyên Azure.")
        subscription = ("--subscription", self.subscription(data))
        group = self.name(data, "group")
        workspace = self.name(data, "workspace")
        region = self.name(data, "region")
        if region not in {item["name"] for item in self.locations(data)}:
            raise ValueError("Region không có trong subscription.")
        if self.command("group", "exists", *subscription, "--name", group):
            raise ValueError("Resource Group đã tồn tại. Hãy chọn tên mới để tạo một môi trường riêng.")
        self.command("group", "create", *subscription, "--name", group, "--location", region)
        self.command("ml", "workspace", "create", *subscription, "--resource-group", group,
                     "--name", workspace, "--location", region, timeout=900)
        return {"name": workspace, "group": group}

    def load_job_bundle(self, scope, job, activate):
        self.root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="download-", dir=self.root) as directory:
            export = Path(directory)
            self.command("ml", "job", "download", *scope, "--name", job,
                         "--output-name", "model_bundle", "--download-path", str(export), timeout=180)
            if blocked := next(export.rglob("blocked.json"), None):
                try:
                    report = json.loads(blocked.read_text(encoding="utf-8"))
                    missing = [f"{split}/{label}" for split, counts in report["reviewed_quality_support"].items()
                               for label, count in counts.items() if count == 0]
                except (OSError, KeyError, TypeError, ValueError, AttributeError):
                    missing = []
                if missing:
                    raise ValueError("Job đã hoàn tất nhưng chưa xuất bundle. Thiếu nhãn đã duyệt: "
                                     + ", ".join(missing) + ". Hãy cập nhật manifest trước khi huấn luyện lại.")
                raise ValueError("Job đã hoàn tất nhưng chưa xuất bundle. Xem blocked.json trong output model_bundle trên Azure.")
            candidates = [path.parent for path in export.rglob("metadata.json")
                          if (path.parent / "weights.pt").is_file()]
            if len(candidates) != 1:
                raise ValueError("Output model_bundle phải có đúng một cặp metadata.json và weights.pt.")
            bundle = self.root / job
            if bundle.exists():
                return activate(candidates[0])
            staging = export / "local-bundle"
            staging.mkdir()
            for filename in ("metadata.json", "weights.pt"):
                shutil.copyfile(candidates[0] / filename, staging / filename)
            staging.rename(bundle)
            try:
                return activate(bundle)
            except Exception:
                shutil.rmtree(bundle)
                raise
