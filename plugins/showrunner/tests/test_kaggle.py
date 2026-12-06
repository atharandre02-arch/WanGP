# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import json
import hashlib
import shutil
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path

from plugins.showrunner.kaggle import (
    KaggleError, KaggleJobs, KaggleCLI, MANIFEST_FILE, RESULTS_FILE,
    initialize_worker_template, keep_approved_take_selected,
)
from plugins.showrunner.kaggle_worker.worker import _worker_source_sha256, run_manifest


class FakeKaggle:
    def __init__(self, *, push_error=False, create_error=False, result_identity=True,
                 result_worker_identity=True, dataset_version=1, dataset_status="ready",
                 dataset_status_error=None, kernel_status_error=None):
        self.push_error = push_error
        self.create_error = create_error
        self.result_identity = result_identity
        self.result_worker_identity = result_worker_identity
        self.dataset_version = dataset_version
        self.dataset_status = dataset_status
        self.dataset_status_error = dataset_status_error
        self.kernel_status_error = kernel_status_error
        self.pushes = 0
        self.creates = 0
        self.events = []
        self.manifest = None
        self.remote_output = None
        self.push_args = None

    def run(self, command, *, cwd=None, **_kwargs):
        args = command[1:]
        if args[:2] == ["datasets", "create"]:
            self.creates += 1
            self.events.append("datasets create")
            self.create_args = list(args)
            package = Path(args[args.index("-p") + 1])
            self.manifest = json.loads((package / MANIFEST_FILE).read_text(encoding="utf-8"))
            self.dataset_metadata = json.loads((package / "dataset-metadata.json").read_text(encoding="utf-8"))
            self.package_files = {path.name for path in package.iterdir() if path.is_file()}
            with zipfile.ZipFile(package / "wangp-assets.zip") as archive:
                self.asset_files = archive.namelist()
            self.dataset_ref = self.manifest["kaggle_references"]["job_dataset_source"]
            if self.create_error:
                raise subprocess.TimeoutExpired(command, 120)
            return subprocess.CompletedProcess(command, 0, "created", "")
        if args[:2] == ["datasets", "status"]:
            self.events.append("datasets status")
            if self.dataset_status_error:
                return subprocess.CompletedProcess(command, 1, "", self.dataset_status_error)
            return subprocess.CompletedProcess(command, 0, json.dumps({
                "status": self.dataset_status, "current_version_number": self.dataset_version,
            }), "")
        if args[:2] == ["kernels", "push"]:
            self.pushes += 1
            self.events.append("kernels push")
            self.push_args = list(args)
            bundle = Path(args[args.index("-p") + 1])
            metadata = json.loads((bundle / "kernel-metadata.json").read_text(encoding="utf-8"))
            assert self.dataset_ref in metadata["dataset_sources"]
            if self.push_error:
                raise subprocess.TimeoutExpired(command, 120)
            return subprocess.CompletedProcess(command, 0, "pushed", "")
        if args[:2] == ["kernels", "status"]:
            if self.kernel_status_error:
                return subprocess.CompletedProcess(command, 1, "", self.kernel_status_error)
            return subprocess.CompletedProcess(command, 0, "owner/showrunner-worker has status \"KernelWorkerStatus.COMPLETE\"", "")
        if args[:2] == ["kernels", "output"]:
            output = Path(args[args.index("-p") + 1])
            output.mkdir(parents=True, exist_ok=True)
            if self.remote_output is not None:
                for source in self.remote_output.rglob("*"):
                    if source.is_file():
                        target = output / source.relative_to(self.remote_output)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(source, target)
                return subprocess.CompletedProcess(command, 0, "downloaded", "")
            (output / "shot.mp4").write_bytes(b"video")
            identity = self.manifest["manifest_sha256"] if self.result_identity else "wrong"
            payload = {"schema_version": 1, "request_id": self.manifest["request_id"],
                       "manifest_sha256": identity,
                       "worker_source_sha256": (self.manifest["worker_source_sha256"]
                                                 if self.result_worker_identity else "wrong"),
                       "shots": [{"shot_id": item["shot_id"], "status": "done", "outputs": ["shot.mp4"]}
                                 for item in self.manifest["shots"]]}
            (output / RESULTS_FILE).write_text(json.dumps(payload), encoding="utf-8")
            return subprocess.CompletedProcess(command, 0, "downloaded", "")
        raise AssertionError(f"Unexpected Kaggle CLI call: {args}")


class KaggleJobsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.production = self.root / "production"
        self.production.mkdir()
        self.kernel = self.root / "kernel"
        self.kernel.mkdir()
        shutil.copy2(Path(__file__).parent.parent / "kaggle_worker/worker.py", self.kernel / "worker.py")
        (self.kernel / "worker-config.json").write_text(json.dumps({
            "schema_version": 1, "wangp_root": "", "supported_model_types": ["wan"], "model_datasets": [],
        }), encoding="utf-8")
        (self.kernel / "kernel-metadata.json").write_text(json.dumps({
            "id": "owner/showrunner-worker", "title": "showrunner-worker", "code_file": "worker.py",
            "language": "python", "kernel_type": "script", "is_private": "true", "enable_gpu": "true",
            "machine_shape": "NvidiaTeslaT4", "dataset_sources": ["owner/models"],
            "model_sources": ["owner/model/framework/variation/7"],
        }), encoding="utf-8")
        self.media = self.root / "reference.png"
        self.media.write_bytes(b"reference")
        self.fake = FakeKaggle()
        self.lock_root = self.root / "shared-locks"
        self.jobs = KaggleJobs(self.production, cli=KaggleCLI(runner=self.fake.run, which=lambda _: "kaggle"), lock_root=self.lock_root)
        self.shots = [
            {"shot_id": "s1", "template": "gen_video/Example", "model_type": "wan",
             "settings": {"model_type": "wan", "prompt": "A scene", "image_refs": [str(self.media)]}, "title": "Wide shot",
             "cast": ["c1"], "cast_references": [{"id": "c1", "name": "Mira", "role": "place", "image_ref_index": 0}]},
            {"shot_id": "s2", "template": "gen_video/Example", "model_type": "wan",
             "settings": {"model_type": "wan", "prompt": "Another scene", "image_refs": [str(self.media)]}},
        ]

    def tearDown(self):
        self.temp.cleanup()

    def test_manifest_round_trip_keeps_identity_references_and_groups(self):
        submitted = self.jobs.submit(self.kernel, "request-001", self.shots, {"image_refs"})
        manifest = self.fake.manifest
        self.assertEqual(submitted["status"], "submitted")
        self.assertEqual(manifest["request_id"], "request-001")
        self.assertEqual(manifest["kaggle_references"]["dataset_sources"], ["owner/models", self.fake.dataset_ref])
        self.assertEqual(manifest["kaggle_references"]["model_sources"], ["owner/model/framework/variation/7"])
        self.assertEqual(manifest["kaggle_references"]["machine_shape"], "NvidiaTeslaT4")
        self.assertEqual(manifest["kaggle_references"]["enable_gpu"], "true")
        self.assertEqual(manifest["kaggle_references"]["job_dataset_source"], self.fake.dataset_ref)
        self.assertEqual(manifest["kaggle_references"]["job_dataset_version"], 1)
        self.assertEqual(manifest["kaggle_references"]["model_datasets"], [])
        self.assertEqual(submitted["dataset_version"], 1)
        self.assertEqual(self.fake.events, ["datasets create", "datasets status", "kernels push"])
        self.assertEqual(self.fake.push_args[:4], ["kernels", "push", "--accelerator", "NvidiaTeslaT4"])
        self.assertEqual(self.fake.creates, 1)
        self.assertEqual(self.fake.package_files, {
            MANIFEST_FILE, "worker-config.json", "wangp-assets.zip", "dataset-metadata.json",
        })
        self.assertEqual(self.fake.dataset_metadata["id"], self.fake.dataset_ref)
        self.assertEqual(self.fake.dataset_metadata["licenses"], [{"name": "other"}])
        self.assertNotIn("--public", self.fake.create_args)
        self.assertEqual(self.fake.create_args[self.fake.create_args.index("--dir-mode") + 1], "skip")
        self.assertEqual(self.fake.asset_files, [
            f"wangp-assets/{hashlib.sha256(b'reference').hexdigest()}.png",
        ])
        self.assertIn(self.fake.dataset_ref, json.loads(
            (self.production / "kaggle/request-001/kernel/kernel-metadata.json").read_text(encoding="utf-8")
        )["dataset_sources"])
        self.assertEqual(manifest["groups"], [{"template": "gen_video/Example", "model_type": "wan", "shot_ids": ["s1", "s2"]}])
        self.assertEqual(manifest["shots"][0]["cast_references"][0]["name"], "Mira")
        self.assertEqual(manifest["shots"][0]["title"], "Wide shot")
        self.assertEqual(manifest["shots"][0]["settings"]["image_refs"], [manifest["shots"][1]["settings"]["image_refs"][0]])
        self.assertTrue((self.production / "kaggle/request-001/dataset" / manifest["shots"][0]["settings"]["image_refs"][0]).is_file())
        self.assertEqual(manifest["manifest_sha256"], submitted["manifest_sha256"])

    def test_model_dataset_version_is_verified_before_private_job_staging(self):
        worker_config_path = self.kernel / "worker-config.json"
        worker_config = json.loads(worker_config_path.read_text(encoding="utf-8"))
        worker_config["model_datasets"] = [{"source": "owner/models", "version": 1}]
        worker_config_path.write_text(json.dumps(worker_config), encoding="utf-8")

        submitted = self.jobs.submit(self.kernel, "request-025", self.shots[:1], {"image_refs"})
        self.assertEqual(submitted["status"], "submitted")
        self.assertEqual(self.fake.events, [
            "datasets status", "datasets create", "datasets status", "kernels push",
        ])
        self.assertEqual(self.fake.manifest["kaggle_references"]["model_datasets"], [
            {"source": "owner/models", "version": 1},
        ])

    def test_model_dataset_version_mismatch_is_rejected_before_kernel_push(self):
        worker_config_path = self.kernel / "worker-config.json"
        worker_config = json.loads(worker_config_path.read_text(encoding="utf-8"))
        worker_config["model_datasets"] = [{"source": "owner/models", "version": 1}]
        worker_config_path.write_text(json.dumps(worker_config), encoding="utf-8")
        self.fake.dataset_version = 2

        with self.assertRaisesRegex(KaggleError, "must be ready at version 1"):
            self.jobs.submit(self.kernel, "request-026", self.shots[:1], {"image_refs"})
        self.assertEqual(self.fake.creates, 0)
        self.assertEqual(self.fake.pushes, 0)

    def test_public_kernel_is_rejected_before_staging_or_cli_submission(self):
        metadata_path = self.kernel / "kernel-metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["is_private"] = "false"
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        with self.assertRaisesRegex(KaggleError, "must remain private"):
            self.jobs.submit(self.kernel, "request-021", self.shots[:1], {"image_refs"})
        self.assertEqual(self.fake.creates, 0)
        self.assertEqual(self.fake.pushes, 0)

    def test_kernel_title_slug_mismatch_is_rejected_before_staging(self):
        metadata_path = self.kernel / "kernel-metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["title"] = "Unrelated kernel title"
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

        with self.assertRaisesRegex(KaggleError, "title must match the kernel id slug"):
            self.jobs.submit(self.kernel, "request-040", self.shots[:1], {"image_refs"})

        self.assertEqual(self.fake.creates, 0)
        self.assertEqual(self.fake.pushes, 0)

    def test_runtime_dependency_install_requires_kernel_internet(self):
        worker_config_path = self.kernel / "worker-config.json"
        worker_config = json.loads(worker_config_path.read_text(encoding="utf-8"))
        worker_config["install_runtime_dependencies"] = True
        worker_config_path.write_text(json.dumps(worker_config), encoding="utf-8")

        with self.assertRaisesRegex(KaggleError, "Enable Kaggle kernel internet"):
            self.jobs.submit(self.kernel, "request-041", self.shots[:1], {"image_refs"})

        self.assertEqual(self.fake.creates, 0)
        self.assertEqual(self.fake.pushes, 0)

    def test_completed_outputs_are_identity_checked_and_reconciled(self):
        self.jobs.submit(self.kernel, "request-002", self.shots[:1], {"image_refs"})
        status = self.jobs.status("request-002")
        self.assertEqual(status["status"], "complete")
        self.assertEqual(status["dataset_version"], 1)
        self.assertEqual(self.jobs.state("request-002")["shot_settings"]["s1"]["template"], "gen_video/Example")
        results = self.jobs.result_files("request-002")
        self.assertEqual(results[0][0]["shot_id"], "s1")
        self.assertTrue(results[0][1].is_file())
        self.jobs.mark_reconciled("request-002", "s1")
        self.assertEqual(self.jobs.state("request-002")["status"], "reconciled")
        self.assertEqual(self.jobs.status("request-002")["status"], "reconciled")

    def test_verified_complete_results_survive_a_later_kernel_status_error(self):
        self.jobs.submit(self.kernel, "request-022", self.shots[:1], {"image_refs"})
        self.assertEqual(self.jobs.status("request-022")["status"], "complete")
        # The outputs are already downloaded and checked; a later CLI failure must not discard them.
        self.fake.kernel_status_error = "KernelNotFoundError: kernel not found"
        status = self.jobs.status("request-022")
        self.assertEqual(status["status"], "complete")
        self.assertEqual([item["shot_id"] for item in status["results"]], ["s1"])

    def test_manifest_runs_through_worker_and_reconciles_as_a_reviewable_take(self):
        source = self.root / "wangp-source"
        (source / "shared").mkdir(parents=True)
        (source / "wgp.py").write_text("# source", encoding="utf-8")
        (source / "shared" / "api.py").write_text("# API", encoding="utf-8")
        output = self.root / "worker-output"
        self.fake.remote_output = output
        self.jobs.submit(self.kernel, "request-019", self.shots[:1], {"image_refs"})
        dataset = self.production / "kaggle/request-019/dataset"

        class FakeResult:
            success = True
            errors = []

        class FakeSession:
            def __init__(self, *, output_dir, **_kwargs):
                self.output_dir = Path(output_dir)

            def ensure_ready(self):
                return self

            def get_model_metadata(self, _model_type):
                return {"main_output": ["video"]}

            def run_task(self, _settings):
                video = self.output_dir / "generated.mp4"
                video.write_bytes(b"worker video")
                result = FakeResult()
                result.generated_files = [str(video)]
                return result

            def close(self):
                pass

        result = run_manifest(dataset / MANIFEST_FILE, output_dir=output, source_root=source,
                              session_factory=FakeSession)
        self.assertEqual(result["shots"][0]["status"], "done")
        self.assertEqual((output / result["shots"][0]["outputs"][0]).read_bytes(), b"worker video")
        status = self.jobs.status("request-019")
        self.assertEqual(status["status"], "complete")
        imported = self.jobs.result_files("request-019")
        self.assertEqual(imported[0][0]["shot_id"], "s1")
        self.assertEqual(imported[0][1].read_bytes(), b"worker video")
        self.jobs.mark_reconciled("request-019", "s1")
        self.assertEqual(self.jobs.status("request-019")["status"], "reconciled")

    def test_unknown_completion_is_never_pushed_twice(self):
        self.fake.push_error = True
        submitted = self.jobs.submit(self.kernel, "request-003", self.shots[:1], {"image_refs"})
        self.assertEqual(submitted["status"], "unknown_after_push")
        self.assertIn("timed out", submitted["error"])
        self.assertEqual(self.jobs.state("request-003")["status"], "unknown_after_push")
        self.assertIn("timed out", self.jobs.state("request-003")["kernel_submit_error"])
        with self.assertRaisesRegex(KaggleError, "already exists"):
            self.jobs.submit(self.kernel, "request-003", self.shots[:1], {"image_refs"})
        self.assertEqual(self.fake.pushes, 1)

    def test_kernel_status_error_is_persisted_without_resubmitting(self):
        self.fake.kernel_status_error = "403 permission denied"
        submitted = self.jobs.submit(self.kernel, "request-020", self.shots[:1], {"image_refs"})
        self.assertEqual(submitted["status"], "submitted")
        with self.assertRaisesRegex(KaggleError, "permission denied"):
            self.jobs.status("request-020")
        state = self.jobs.state("request-020")
        self.assertEqual(state["status"], "unknown_after_push")
        self.assertIn("permission denied", state["kernel_status_error"])
        self.assertEqual(self.fake.pushes, 1)

    def test_kaggle_cli_kernel_worker_enum_status_is_parsed(self):
        self.assertEqual(
            KaggleJobs._remote_status('andreathar/example has status "KernelWorkerStatus.ERROR"'),
            "failed",
        )
        self.assertEqual(
            KaggleJobs._remote_status('andreathar/example has status "KernelWorkerStatus.COMPLETE"'),
            "complete",
        )

    def test_uncertain_dataset_create_reconciles_before_the_only_kernel_push(self):
        self.fake.create_error = True
        submitted = self.jobs.submit(self.kernel, "request-012", self.shots[:1], {"image_refs"})
        self.assertEqual(submitted["status"], "unknown_dataset_create")
        self.assertIn("timed out", submitted["error"])
        self.assertEqual(self.jobs.state("request-012")["status"], "unknown_dataset_create")
        self.fake.create_error = False
        status = self.jobs.status("request-012")
        self.assertEqual(status["status"], "submitted")
        self.assertEqual(self.fake.creates, 1)
        self.assertEqual(self.fake.pushes, 1)
        self.assertEqual(self.fake.events, [
            "datasets create", "datasets status", "kernels push",
        ])

    def test_not_yet_visible_dataset_keeps_job_locked_until_same_job_reconciles(self):
        self.fake.create_error = True
        self.fake.dataset_status_error = "404 dataset not found"
        result = self.jobs.submit(self.kernel, "request-017", self.shots[:1], {"image_refs"})
        self.assertEqual(result["status"], "unknown_dataset_create")
        result = self.jobs.status("request-017")
        self.assertEqual(result["status"], "unknown_dataset_create")
        self.assertIn("not visible yet", result["error"])
        self.assertEqual(self.fake.creates, 1)
        self.assertEqual(self.fake.pushes, 0)
        with self.assertRaisesRegex(KaggleError, "reserved by job"):
            KaggleJobs(self.root / "another-production", cli=KaggleCLI(
                runner=self.fake.run, which=lambda _: "kaggle"
            ), lock_root=self.lock_root).submit(self.kernel, "request-018", self.shots[:1], {"image_refs"})
        self.fake.dataset_status_error = None
        self.assertEqual(self.jobs.status("request-017")["status"], "submitted")
        self.assertEqual(self.fake.creates, 1)
        self.assertEqual(self.fake.pushes, 1)

    def test_unexpected_dataset_version_never_attaches_or_pushes_kernel(self):
        self.fake.dataset_version = 2
        result = self.jobs.submit(self.kernel, "request-013", self.shots[:1], {"image_refs"})
        self.assertEqual(result["status"], "failed")
        self.assertIn("Expected unique per-job dataset version 1", result["error"])
        self.assertEqual(self.fake.pushes, 0)

    def test_dataset_pending_keeps_lock_and_pushes_only_after_ready(self):
        self.fake.dataset_status = "running"
        result = self.jobs.submit(self.kernel, "request-014", self.shots[:1], {"image_refs"})
        self.assertEqual(result["status"], "dataset_pending")
        self.assertEqual(self.fake.pushes, 0)
        other = KaggleJobs(self.root / "another-production", cli=KaggleCLI(runner=self.fake.run, which=lambda _: "kaggle"),
                           lock_root=self.lock_root)
        with self.assertRaisesRegex(KaggleError, "reserved by job"):
            other.submit(self.kernel, "request-015", self.shots[:1], {"image_refs"})
        self.fake.dataset_status = "ready"
        self.assertEqual(self.jobs.status("request-014")["status"], "submitted")
        self.assertEqual(self.fake.pushes, 1)

    def test_one_configured_kernel_cannot_be_submitted_from_two_productions(self):
        self.jobs.submit(self.kernel, "request-008", self.shots[:1], {"image_refs"})
        other = KaggleJobs(self.root / "another-production", cli=KaggleCLI(runner=self.fake.run, which=lambda _: "kaggle"),
                           lock_root=self.lock_root)
        with self.assertRaisesRegex(KaggleError, "reserved by job"):
            other.submit(self.kernel, "request-009", self.shots[:1], {"image_refs"})
        self.assertEqual(self.fake.pushes, 1)

    def test_mismatched_results_are_not_accepted(self):
        self.fake.result_identity = False
        self.jobs.submit(self.kernel, "request-004", self.shots[:1], {"image_refs"})
        status = self.jobs.status("request-004")
        self.assertEqual(status["status"], "output_pending")
        self.assertIn("identity", status["error"])

    def test_worker_source_hash_is_verified_in_downloaded_results(self):
        self.fake.result_worker_identity = False
        self.jobs.submit(self.kernel, "request-016", self.shots[:1], {"image_refs"})
        status = self.jobs.status("request-016")
        self.assertEqual(status["status"], "output_pending")
        self.assertIn("identity", status["error"])

    def test_missing_cli_and_auth_failure_are_explicit(self):
        missing = KaggleJobs(self.production, cli=KaggleCLI(which=lambda _: None))
        with self.assertRaisesRegex(KaggleError, "not installed"):
            missing.submit(self.kernel, "request-005", self.shots[:1], {"image_refs"})

        def unauthenticated(command, **_kwargs):
            return subprocess.CompletedProcess(command, 1, "", "401 authentication failed")

        denied = KaggleJobs(self.root / "other-production", cli=KaggleCLI(runner=unauthenticated, which=lambda _: "kaggle"))
        result = denied.submit(self.kernel, "request-006", self.shots[:1], {"image_refs"})
        self.assertIn("exit code 1", result["error"])
        self.assertEqual(denied.state("request-006")["status"], "unknown_dataset_create")

    def test_approved_take_remains_selected_during_reconciliation(self):
        shot = {"chosen_take": "user-take", "takes": [
            {"id": "older", "verdict": {"by": "deepy", "ok": True}},
            {"id": "user-take", "verdict": {"by": "user", "ok": True}},
        ]}
        self.assertTrue(keep_approved_take_selected(shot))
        shot["takes"][1]["verdict"]["ok"] = False
        self.assertFalse(keep_approved_take_selected(shot))

    def test_bundled_template_initializes_without_overwriting_and_enforces_model_allowlist(self):
        worker = initialize_worker_template(self.root / "settings" / "kaggle-worker")
        self.assertTrue((worker / "worker.py").is_file())
        metadata_path = worker / "kernel-metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["id"] = "owner/showrunner-worker"
        metadata["title"] = "showrunner-worker"
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        config_path = worker / "worker-config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config_path.write_text(json.dumps(config), encoding="utf-8")
        with self.assertRaisesRegex(KaggleError, "model_type values"):
            self.jobs.submit(worker, "request-010", self.shots[:1], {"image_refs"})
        config["supported_model_types"] = ["wan"]
        config_path.write_text(json.dumps(config), encoding="utf-8")
        self.jobs.submit(worker, "request-011", self.shots[:1], {"image_refs"})
        self.assertEqual(self.fake.pushes, 1)
        self.assertEqual(self.fake.manifest["worker_source_sha256"], _worker_source_sha256(worker))
        worker_file = worker / "worker.py"
        worker_file.write_text("user edit", encoding="utf-8")
        initialize_worker_template(worker)
        self.assertEqual(worker_file.read_text(encoding="utf-8"), "user edit")


if __name__ == "__main__":
    unittest.main()
