"""Exercise cloud authentication, origin boundaries and explicit intake approval.

Uses isolated fixtures and mock Azure jobs, never submits paid work.
Run with `python -m tests.smoke_cloud` inside the Linux Azure image.
"""

from base64 import b64encode
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from webapp.server import Handler
from webapp.labeling.intake import ReviewIntake
from webapp.azure.setup import AzureSetup
from webapp.labeling.reviewed_training import merge_intake_labels
from webapp.prediction.models import receive_azure_bundle


class ModelPublication(unittest.TestCase):
    @patch.dict(os.environ, {"EKYC_AZURE_AUTO_ACTIVATE": "0"})
    @patch("webapp.prediction.models.subprocess.run")
    def test_candidate_validation_keeps_serving_model(self, run):
        server = SimpleNamespace(active_model={"name": "serving"}, local_score=object())
        previous = server.local_score
        run.return_value.stdout = '{"has_quality_head": true}'
        self.assertTrue(receive_azure_bundle(server, Path("candidate"), name="job")["has_quality_head"])
        self.assertEqual(server.active_model, {"name": "serving"})
        self.assertIs(server.local_score, previous)
        self.assertEqual(run.call_count, 1)

    @patch.dict(os.environ, {"EKYC_AZURE_AUTO_ACTIVATE": "1"})
    @patch("webapp.prediction.models.activate_bundle")
    def test_existing_activation_mode_is_preserved(self, activate):
        server = object()
        receive_azure_bundle(server, Path("candidate"), name="job")
        activate.assert_called_once_with(server, Path("candidate"), source="azure", name="job")


class CloudBoundaries(unittest.TestCase):
    def setUp(self):
        self.auth = "Basic " + b64encode(b"ekyc:test-password-at-least-20-chars").decode()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.cloud_auth = self.auth.encode()
        self.server.cloud_origin = "https://cloud.example.test"
        self.server.cloud_additional_origins = {"https://proxy.example.test"}
        self.server.labeling_page = SimpleNamespace(lock=__import__('threading').RLock())
        self.server.review_intake = Mock()
        self.server.review_intake.status.return_value = {"received": 1, "reviewed": 0}
        self.server.active_model = None
        self.server.model_error = ""
        self.server.review = None
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def request(self, path, *, method="GET", auth=True, origin=None, host="cloud.example.test"):
        headers = {"Host": host}
        if auth: headers["Authorization"] = self.auth
        body = None
        if method == "POST":
            headers.update({"Content-Type": "application/json", "X-EKYC-Label": "1"})
            body = b"{}"
        if origin: headers["Origin"] = origin
        client = HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        try:
            client.request(method, path, body=body, headers=headers)
            response = client.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally: client.close()

    def test_all_application_pages_require_authentication(self):
        for path in ["/", "/label", "/models", "/azure-setup", "/api/model", "/assets/api.js"]:
            status, headers, _ = self.request(path, auth=False)
            self.assertEqual(status, 401, path)
            self.assertIn("WWW-Authenticate", headers)
        self.assertEqual(self.request("/healthz", auth=False)[0], 200)
        self.assertEqual(self.request("/api/label/intake-status", method="POST", auth=False)[0], 401)
        self.server.review_intake.status.assert_not_called()

    def test_authenticated_page_and_api(self):
        self.assertEqual(self.request("/label")[0], 200)
        result = self.request("/api/label/intake-status", method="POST", origin="https://cloud.example.test")
        self.assertEqual(result[0], 200)
        self.server.review_intake.status.assert_called_once()

    def test_public_demo_opens_pages_and_status_without_challenge(self):
        self.server.cloud_public_demo = True
        for path in ['/', '/label', '/models', '/azure-setup', '/monitoring', '/api/model']:
            status, headers, _ = self.request(path, auth=False)
            self.assertEqual(status, 200, path)
            self.assertNotIn('WWW-Authenticate', headers)
        self.assertEqual(self.request('/api/label/intake-status', method='POST', auth=False,
                                     origin='https://cloud.example.test')[0], 200)

    def test_public_demo_cannot_start_jobs_or_change_configuration(self):
        self.server.cloud_public_demo = True
        for path in ['/api/label/intake-train', '/api/label/train', '/api/label/save',
                     '/api/azure-setup/create', '/api/azure-setup/configure-boot',
                     '/api/azure-setup/delete-group', '/api/azure-setup/reuse-job',
                     '/api/operations/training', '/api/operations/azure/submit', '/api/models/activate']:
            status, headers, _ = self.request(path, method='POST', auth=False)
            self.assertEqual(status, 403, path)
            self.assertNotIn('WWW-Authenticate', headers)
        self.server.review_intake.sync.assert_not_called()

    def test_cross_origin_and_unknown_host_rejected(self):
        for origin,host in [("https://evil.example", "cloud.example.test"),
                            ("https://cloud.example.test", "evil.example")]:
            self.assertEqual(self.request("/api/label/intake-status", method="POST", origin=origin, host=host)[0],403)
        self.server.review_intake.status.assert_not_called()

    def test_only_configured_proxy_origin_allowed(self):
        self.assertEqual(self.request("/api/label/intake-status", method="POST", origin="https://proxy.example.test")[0],200)

    def test_local_operator_behavior_is_preserved(self):
        self.server.cloud_auth = None
        self.server.cloud_origin = None
        host = f"127.0.0.1:{self.server.server_port}"
        self.assertEqual(self.request("/api/label/intake-status", method="POST", auth=False,
                                     origin="http://"+host, host=host)[0],200)


class ExplicitApproval(unittest.TestCase):
    def test_reviewed_existing_train_label_updates_without_duplicate_image(self):
        rows = [{"sha256":"a","split":"train","label":"Passport","quality_status":"","quality_source":"unreviewed"}]
        additions, changed = merge_intake_labels(rows,{"a":(Path('a.jpg'),"Passport","Glare")})
        self.assertEqual(additions,[])
        self.assertTrue(changed)
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['quality_source'],'reviewed')
        self.assertEqual(rows[0]['quality_status'],'Glare')

    def test_held_out_images_cannot_be_used_for_retraining(self):
        for split in ['validation','val','test']:
            rows=[{"sha256":"a","split":split,"label":"Passport","quality_status":"Clear","quality_source":"reviewed"}]
            with self.assertRaises(ValueError):
                merge_intake_labels(rows,{"a":(Path('a.jpg'),"Passport","Glare")})
            self.assertEqual(rows[0]['quality_status'],'Clear')

    def test_explicit_retrain_can_reuse_unchanged_approved_dataset(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, {"EKYC_REVIEW_AUTO_TRAIN":"0"}):
            intake=ReviewIntake(Mock(),Path(directory),'https://studio.example.test')
            intake.candidates=Mock(return_value={'a':(Path('a.jpg'),'Passport','Glare')})
            boot=Mock()
            config={'mode':'folder','subscription':'s','group':'g','workspace':'w','manifest':'m'}
            boot.snapshot.return_value={'resources':config,'state':'configured'}
            boot.setup.login_status.return_value={'state':'connected'}
            boot.setup.operation_lock=__import__('threading').Lock()
            boot.publish_reviewed.side_effect=lambda prepare: prepare()
            with patch('webapp.labeling.intake.publish_intake',return_value=None):
                intake.sync(boot,approved=True)
            boot.train_reviewed.assert_called_once_with(config)
            self.assertEqual(len(list((Path(directory)/'approvals').glob('*.json'))),1)

    def test_completed_annotation_does_not_automatically_start_cloud_job(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, {"EKYC_REVIEW_AUTO_TRAIN": "0"}):
            intake = ReviewIntake(Mock(), Path(directory), "https://studio.example.test")
            intake.candidates = Mock(return_value={"a": (Path(directory)/"a.jpg", "Passport", "Glare")})
            boot = Mock()
            boot.snapshot.return_value = {"resources": {"mode":"folder","subscription":"s","group":"g","workspace":"w","manifest":"m"},"state":"configured"}
            boot.setup.login_status.return_value = {"state":"connected"}
            intake.sync(boot)
            boot.publish_reviewed.assert_not_called()
            intake.sync(boot, approved=True)
            boot.publish_reviewed.assert_called_once()

    def test_empty_review_batch_cannot_start_job(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, {"EKYC_REVIEW_AUTO_TRAIN": "0"}):
            intake = ReviewIntake(Mock(), Path(directory), "https://studio.example.test")
            boot = Mock()
            with self.assertRaises(ValueError): intake.sync(boot, approved=True)
            boot.publish_reviewed.assert_not_called()

    def test_managed_identity_does_not_launch_device_login(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, {
            "EKYC_AZURE_MANAGED_IDENTITY_CLIENT_ID":"c25d6baf-f411-4038-b967-c7c3c064bf11",
            "EKYC_AZURE_WIZARD_CONFIG":directory,
        }):
            setup = AzureSetup("az", Path(directory))
            setup.command = Mock(side_effect=[RuntimeError("no session"), []])
            with patch("subprocess.Popen") as popen:
                self.assertEqual(setup.start_login()["state"], "connected")
                popen.assert_not_called()
            self.assertEqual(setup.command.call_args.args[:2], ("login","--identity"))


if __name__ == "__main__": unittest.main()
