"""Submit requested Azure ML training jobs and resume explicitly configured jobs."""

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


LOGGER = logging.getLogger("ekyc.demo")
TERMINAL_FAILURES = {"failed", "canceled", "cancelled", "notresponding"}


class AzureBoot:
    def __init__(self, setup, activate):
        self.setup = setup
        self.activate = activate
        self.path = setup.root / "boot-training.json"
        self.resume_job = os.getenv("EKYC_AZURE_RESUME_JOB", "")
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
            state = "unconfigured" if self.config is None else "starting" if self.resume_job else "configured"
            self.state = {"state": state}

    def read_config(self):
        if self.path.is_file():
            data = json.loads(self.path.read_text(encoding="utf-8"))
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
            self.save_config(config)
            self.resume_job = ""
            self.job = f"ekyc-boot-{uuid4().hex}"
            self.state = {"state": "starting", "job": self.job}
        self.start()

    def save_config(self, config):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.path.parent) as directory:
            temporary = Path(directory) / self.path.name
            temporary.write_text(json.dumps(config), encoding="utf-8")
            temporary.replace(self.path)
        self.config = config

    def detach_group(self, subscription, group):
        with self.lock:
            if (self.config is None or self.config["subscription"] != subscription
                    or self.config["group"].casefold() != group.casefold()):
                return False
            if self.worker is not None and self.state["state"] in {"starting", "submitting", "loading"}:
                raise ValueError("Webapp đang gửi job hoặc nạp mô hình. Hãy đợi thao tác hiện tại kết thúc rồi thử lại.")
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
            self.save_config(config)
            self.resume_job = ""
            self.job = f"ekyc-reviewed-{uuid4().hex}"
            self.state = {"state": "starting", "job": self.job}
        self.start()
        return self.snapshot()

    def update(self, state, **details):
        with self.lock:
            if self.config is None:
                return False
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
            if not self.update("loading"):
                return
            metadata = self.setup.load_job_bundle(scope, job_name, self.activate)
            self.update("ready", quality=metadata["has_quality_head"])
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
