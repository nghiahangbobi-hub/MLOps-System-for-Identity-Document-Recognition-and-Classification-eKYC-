"""Submit Azure ML training jobs and resume work after a restart."""

import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock, Thread, current_thread
from time import sleep
from uuid import uuid4

from azure.stage import stage
from .resources import resolve
from .submit import ASSET


LOGGER = logging.getLogger("ekyc.webapp")
TERMINAL_FAILURES = {"failed", "canceled", "cancelled", "notresponding"}


class AzureBoot:
    def __init__(self, setup, activate, activate_endpoint=None):
        self.setup = setup
        self.activate = activate
        self.activate_endpoint = activate_endpoint
        self.path = setup.root / "boot-training.json"
        self.resume_job = os.getenv("EKYC_AZURE_RESUME_JOB", "")
        self.saved_job = None
        self.job = self.resume_job or f"ekyc-boot-{uuid4().hex}"
        self.lock = Lock()
        self.worker = None
        self.publication = None
        try:
            self.config = self.read_config()
        except (OSError, KeyError, TypeError, ValueError):
            LOGGER.warning("Invalid Azure boot training configuration")
            self.config = None
            self.state = {"state": "unconfigured", "error": "Cấu hình Azure chưa hợp lệ. Hãy chọn lại tài nguyên."}
        else:
            self.job = self.resume_job or self.saved_job or self.job
            state = "unconfigured" if self.config is None else (
                "starting" if self.resume_job or self.saved_job else "configured")
            self.state = {"state": state}

    def read_config(self):
        if self.path.is_file():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("job"):
                self.saved_job = self.setup.name(data, "job")
            return self.validate(data) if data is not None else None
        archive = os.getenv("EKYC_AZURE_ARCHIVE", "")
        data = {
            "subscription": os.getenv("AZ_SUBSCRIPTION", ""),
            "group": os.getenv("AZ_RESOURCE_GROUP", ""),
            "workspace": os.getenv("AZ_WORKSPACE", ""),
            "compute": os.getenv("EKYC_AZURE_COMPUTE", ""),
            "source": archive or os.getenv("EKYC_AZURE_DATASET", ""),
            "manifest": os.getenv("EKYC_AZURE_MANIFEST", ""),
            "mode": "archive" if archive else "folder",
        }
        return self.validate(data) if all(data.values()) else None

    def validate(self, data):
        config = {field: self.setup.name(data, field) for field in ("group", "workspace", "compute")}
        config["subscription"] = self.setup.subscription(data)
        for field in ("source", "manifest"):
            value = data[field]
            if not isinstance(value, str) or not ASSET.fullmatch(value):
                raise ValueError("Data asset phải có phiên bản theo dạng azureml:tên:phiên_bản.")
            config[field] = value
        if data.get("mode") not in ("archive", "folder"):
            raise ValueError("Hãy chọn loại data asset.")
        config["mode"] = data["mode"]
        return config

    def configure(self, data):
        config = self.validate(resolve(self.setup, data))
        with self.lock:
            if (self.worker is not None or self.state["state"] not in {"unconfigured", "configured", "failed", "ready"}
                    or self.publication and self.publication["state"] == "publishing"):
                raise ValueError("Hãy đợi thao tác Azure hiện tại kết thúc.")
            job = f"ekyc-boot-{uuid4().hex}"
            self.save_config(config, job)
            self.resume_job = ""
            self.job = job
            self.state = {"state": "starting", "job": self.job}
        self.start()

    def save_config(self, config, job=None):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.path.parent) as directory:
            temporary = Path(directory) / self.path.name
            temporary.write_text(json.dumps(dict(config, job=job) if job else config), encoding="utf-8")
            temporary.replace(self.path)
        self.config = config
        self.saved_job = job

    def detach_group(self, subscription, group):
        with self.lock:
            if (self.config is None or self.config["subscription"] != subscription
                    or self.config["group"].casefold() != group.casefold()):
                return False
            if self.worker is not None and self.state["state"] in {"starting", "submitting", "loading", "deploying"}:
                raise ValueError("Webapp đang gửi job, nạp hoặc triển khai mô hình. Hãy đợi thao tác hiện tại kết thúc.")
            self.save_config(None)
            self.state = {"state": "unconfigured"}
            self.resume_job = ""
            self.job = f"ekyc-boot-{uuid4().hex}"
            return True

    def snapshot(self, *, include_publication=True):
        with self.lock:
            if include_publication and self.publication:
                return dict(self.publication, configured=self.config is not None, resources=self.config)
            return dict(self.state, configured=self.config is not None, resources=self.config)

    def publish_reviewed(self, prepare):
        with self.lock:
            if self.worker is not None or self.state["state"] not in {"unconfigured", "configured", "failed", "ready"}:
                raise ValueError("Hãy đợi job hiện tại kết thúc.")
            if self.publication and self.publication["state"] == "publishing":
                raise ValueError("Dữ liệu đang được đăng ký trên Azure.")
            self.publication = {"state": "publishing", "step": "Đang kiểm tra manifest đã duyệt."}
        Thread(target=self.finish_publication, args=(prepare,), daemon=True).start()
        return self.snapshot()

    def publication_step(self, step):
        with self.lock:
            if self.publication and self.publication["state"] == "publishing":
                self.publication["step"] = step

    def finish_publication(self, prepare):
        try:
            prepare()
        except (OSError, KeyError, TypeError, RuntimeError, ValueError) as exc:
            LOGGER.exception("Could not publish reviewed data")
            with self.lock:
                self.publication = {"state": "publication_failed", "step": str(exc)}
        else:
            with self.lock:
                self.publication = None

    def train_reviewed(self, config):
        config = self.validate(config)
        with self.lock:
            if self.worker is not None or self.state["state"] not in {"unconfigured", "configured", "failed", "ready"}:
                raise ValueError("Job hiện tại chưa kết thúc.")
            job = f"ekyc-reviewed-{uuid4().hex}"
            self.save_config(config, job)
            self.resume_job = ""
            self.job = job
            self.state = {"state": "starting", "job": self.job}
        self.start()
        return self.snapshot()

    def update(self, state, **details):
        with self.lock:
            if self.config is None:
                return False
            if state in {"ready", "failed"} and self.saved_job == self.job:
                self.save_config(self.config)
            self.state = {"state": state, "job": self.job, **details}
            return True

    def start(self):
        with self.lock:
            if self.config is None or self.worker is not None or self.state["state"] not in {"starting", "needs_login"}:
                return
            self.state = {"state": "starting", "job": self.job}
            self.worker = Thread(target=self.run, args=(self.config.copy(),), daemon=True)
            self.worker.start()

    def run(self, config):
        job_name = self.job
        try:
            scope = self.setup.scope(config)
            try:
                self.setup.command("account", "get-access-token", "--subscription", config["subscription"],
                                   "--query", "expiresOn")
            except RuntimeError:
                with self.lock:
                    self.state = {"state": "needs_login", "job": self.job}
                    self.worker = None
                return
            if self.resume_job:
                self.setup.name({"job": job_name}, "job")
                job = self.setup.command("ml", "job", "show", *scope, "--name", job_name)
                if job.get("name") != job_name:
                    raise ValueError("Không tìm thấy job Azure cần tiếp tục theo dõi.")
            else:
                try:
                    self.setup.command("ml", "job", "show", *scope, "--name", job_name)
                except RuntimeError:
                    self.submit_job(config, scope, job_name)
            while True:
                with self.lock:
                    if self.config is None:
                        return
                try:
                    job = self.setup.command("ml", "job", "show", *scope, "--name", job_name)
                except RuntimeError:
                    self.update("polling", azure_status="Đang thử kết nối lại với Azure")
                    sleep(30)
                    continue
                status = job.get("status", "Unknown")
                if status.lower() in TERMINAL_FAILURES:
                    raise ValueError(f"Job Azure kết thúc ở trạng thái {status}.")
                if status == "Completed":
                    break
                self.update("polling", azure_status=status)
                sleep(20)
            if self.activate_endpoint is not None and os.getenv("EKYC_AZURE_AUTO_DEPLOY") == "1":
                from .endpoint import rollout

                if not self.update("deploying"):
                    return
                with self.setup.operation_lock:
                    release, key = rollout(self.setup, scope, job_name, os.getenv("AZ_ENDPOINT", ""),
                                           os.getenv("EKYC_AZURE_ENDPOINT_SKU", ""))
                    self.activate_endpoint(release, key)
                self.update("ready", quality=release["quality"], endpoint=release["name"],
                            deployment=release["deployment"])
                return
            if not self.update("loading"):
                return
            metadata = self.setup.load_job_bundle(scope, job_name, self.activate)
            self.update("ready", quality=metadata["has_quality_head"],
                        activated=os.getenv("EKYC_AZURE_AUTO_ACTIVATE", "1") != "0")
        except (ImportError, OSError, KeyError, TypeError, RuntimeError, ValueError) as exc:
            LOGGER.exception("Azure boot training failed")
            self.update("failed", error=str(exc))
        finally:
            with self.lock:
                if self.worker is current_thread():
                    self.worker = None

    def submit_job(self, config, scope, job_name):
        self.update("submitting")
        source_input, manifest_input, filename = (
            ("archive", "reviewed", "train-full-midv.yml") if config["mode"] == "archive"
            else ("dataset", "manifest", "train.yml")
        )
        with TemporaryDirectory(prefix="ekyc-boot-spec-") as directory:
            spec = Path(directory)
            stage(spec, training_only=True)
            try:
                self.setup.command("ml", "job", "create", *scope, "--name", job_name, "--file", str(spec / filename),
                                   "--set", f"compute=azureml:{config['compute']}",
                                   f"inputs.{source_input}.path={config['source']}",
                                   f"inputs.{manifest_input}.path={config['manifest']}", timeout=180)
            except RuntimeError:
                # The CLI may time out after Azure accepts the job.
                self.setup.command("ml", "job", "show", *scope, "--name", job_name)
