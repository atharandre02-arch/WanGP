import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from plugins.showrunner.kaggle_worker import worker as worker_module
from plugins.showrunner.kaggle_worker.worker import (
    RESULTS_FILE,
    STATUS_FILE,
    WorkerError,
    _copy_wangp_source,
    _extract_assets,
    _find_manifest,
    _find_wangp_root,
    _resolve_model_dataset_roots,
    _worker_source_sha256,
    run_manifest,
    validate_manifest,
)


MODEL_TYPE = "test-video-model"


def manifest_with_shots(shots, worker_source_sha256, worker_config):
    grouped = {}
    for shot in shots:
        grouped.setdefault((shot["template"], shot["model_type"]), []).append(shot["shot_id"])
    manifest = {
        "schema_version": 1,
        "request_id": "request-123",
        "kernel_id": "owner/worker",
        "worker_source_sha256": worker_source_sha256,
        "worker_config_sha256": hashlib.sha256(json.dumps(
            worker_config, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        ).encode()).hexdigest(),
        "kaggle_references": {
            "dataset_sources": [
                "owner/wangp-showrunner-test",
                *(item["source"] for item in worker_config.get("model_datasets", [])),
            ],
            "model_datasets": worker_config.get("model_datasets", []),
            "job_dataset_source": "owner/wangp-showrunner-test",
            "job_dataset_version": 1,
        },
        "groups": [{"template": template, "model_type": model_type, "shot_ids": ids}
                   for (template, model_type), ids in grouped.items()],
        "shots": shots,
    }
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    manifest["manifest_sha256"] = hashlib.sha256(encoded).hexdigest()
    return manifest


def shot(shot_id, asset):
    return {
        "shot_id": shot_id,
        "template": "gen_video/default",
        "model_type": MODEL_TYPE,
        "settings": {
            "model_type": MODEL_TYPE,
            "prompt": f"Scene {shot_id}",
            "image_refs": [f"wangp-assets/{asset}"],
        },
    }


class FakeResult:
    success = True
    errors = []


class FakeSession:
    def __init__(self, *, output_dir, fail_on=None, video_output=True, **_kwargs):
        self.output_dir = output_dir
        self.fail_on = fail_on
        self.video_output = video_output
        self.calls = []
        self.media_snapshots = []
        self.closed = False

    def ensure_ready(self):
        return self

    def get_model_metadata(self, model_type):
        return {"main_output": ["video"] if self.video_output else ["image"], "model_type": model_type}

    def run_task(self, settings):
        self.calls.append(settings)
        self.media_snapshots.append(Path(settings["image_refs"][0]).read_bytes())
        if self.fail_on == settings["prompt"]:
            raise RuntimeError("model unavailable")
        path = self.output_dir / f"generated-{len(self.calls)}.mp4"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fake video")
        result = FakeResult()
        result.generated_files = [str(path)]
        return result

    def close(self):
        self.closed = True


class KaggleWorkerContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.bundle = self.root / "bundle"
        self.bundle.mkdir()
        (self.bundle / "wangp-assets").mkdir()
        (self.bundle / "wangp-assets" / "reference.png").write_bytes(b"image")
        (self.bundle / "worker.py").write_text("# worker", encoding="utf-8")
        (self.bundle / "kernel-metadata.json").write_text("{}", encoding="utf-8")
        self.output = self.root / "output"
        (self.root / "source" / "shared").mkdir(parents=True)
        (self.root / "source" / "wgp.py").write_text("# source marker", encoding="utf-8")
        (self.root / "source" / "shared" / "api.py").write_text("# API marker", encoding="utf-8")
        self.config = {
            "schema_version": 1,
            "wangp_root": "",
            "supported_model_types": [MODEL_TYPE],
            "model_datasets": [],
        }

    def tearDown(self):
        self.temp.cleanup()

    def _write_manifest(self, shots):
        (self.bundle / "worker-config.json").write_text(json.dumps(self.config), encoding="utf-8")
        with zipfile.ZipFile(self.bundle / "wangp-assets.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            archive.write(self.bundle / "wangp-assets" / "reference.png", "wangp-assets/reference.png")
        source_file = Path(__file__).parent.parent / "kaggle_worker" / "worker.py"
        payload = manifest_with_shots(shots, _worker_source_sha256(source_file), self.config)
        (self.bundle / "wangp-kaggle-manifest.json").write_text(json.dumps(payload), encoding="utf-8")
        return payload

    def test_worker_resolves_staged_media_and_emits_adapter_compatible_results(self):
        manifest = self._write_manifest([shot("shot-001", "reference.png"), shot("shot-002", "reference.png")])
        sessions = []

        def factory(**kwargs):
            session = FakeSession(**kwargs)
            sessions.append(session)
            return session

        result = run_manifest(self.bundle / "wangp-kaggle-manifest.json", output_dir=self.output,
                              source_root=self.root / "source", session_factory=factory)
        self.assertEqual(result["request_id"], manifest["request_id"])
        self.assertEqual(result["manifest_sha256"], manifest["manifest_sha256"])
        self.assertEqual(result["worker_source_sha256"], manifest["worker_source_sha256"])
        self.assertEqual([item["status"] for item in result["shots"]], ["done", "done"])
        for item in result["shots"]:
            output = self.output / item["outputs"][0]
            self.assertTrue(output.is_file())
            self.assertEqual(output.read_bytes(), b"fake video")
        self.assertEqual(len(sessions), 1)
        self.assertEqual(len(sessions[0].calls), 2)
        self.assertEqual(sessions[0].media_snapshots, [b"image", b"image"])
        self.assertNotEqual(sessions[0].calls[0]["image_refs"], [str(self.bundle / "wangp-assets" / "reference.png")])
        self.assertTrue(sessions[0].closed)
        saved = json.loads((self.output / RESULTS_FILE).read_text(encoding="utf-8"))
        status = json.loads((self.output / STATUS_FILE).read_text(encoding="utf-8"))
        self.assertEqual(saved, result)
        self.assertEqual(status["status"], "complete")
        self.assertEqual(status["shots"][0]["shot_id"], "shot-001")

    def test_worker_resolves_kaggle_autoextracted_asset_mount(self):
        manifest = self._write_manifest([shot("shot-017", "reference.png")])
        (self.bundle / "wangp-assets.zip").unlink()
        nested_assets = self.bundle / "wangp-assets" / "wangp-assets"
        nested_assets.mkdir()
        (self.bundle / "wangp-assets" / "reference.png").replace(nested_assets / "reference.png")
        sessions = []

        def factory(**kwargs):
            session = FakeSession(**kwargs)
            sessions.append(session)
            return session

        result = run_manifest(self.bundle / "wangp-kaggle-manifest.json", output_dir=self.output,
                              source_root=self.root / "source", session_factory=factory)
        self.assertEqual(result["shots"][0]["status"], "done")
        self.assertEqual(sessions[0].media_snapshots, [b"image"])
        self.assertEqual(result["manifest_sha256"], manifest["manifest_sha256"])

    def test_worker_discovers_owner_nested_kaggle_dataset_and_assets(self):
        manifest = self._write_manifest([shot("shot-018", "reference.png")])
        input_root = self.root / "kaggle-input"
        dataset_root = input_root / "datasets" / "owner" / "wangp-showrunner-test"
        nested_assets = dataset_root / "wangp-assets" / "wangp-assets"
        nested_assets.mkdir(parents=True)
        (dataset_root / "wangp-kaggle-manifest.json").write_text(
            json.dumps(manifest), encoding="utf-8",
        )
        (dataset_root / "worker-config.json").write_text(
            json.dumps(self.config), encoding="utf-8",
        )
        (nested_assets / "reference.png").write_bytes(b"image")

        found = _find_manifest(input_root=input_root)
        self.assertEqual(found, dataset_root / "wangp-kaggle-manifest.json")
        sessions = []

        def factory(**kwargs):
            session = FakeSession(**kwargs)
            sessions.append(session)
            return session

        result = run_manifest(found, output_dir=self.output, source_root=self.root / "source",
                              session_factory=factory)
        self.assertEqual(result["shots"][0]["status"], "done")
        self.assertEqual(sessions[0].media_snapshots, [b"image"])

    def test_worker_discovers_wangp_source_under_kaggle_owner_mount(self):
        input_root = self.root / "kaggle-input"
        source_root = input_root / "datasets" / "owner" / "wangp-source"
        (source_root / "shared").mkdir(parents=True)
        (source_root / "wgp.py").write_text("# source marker", encoding="utf-8")
        (source_root / "shared" / "api.py").write_text("# API marker", encoding="utf-8")
        self.assertEqual(_find_wangp_root(self.bundle, input_root=input_root), source_root)

    def test_worker_extracts_nested_source_tree_from_kaggle_dataset_archive(self):
        input_root = self.root / "kaggle-input"
        source_dataset = input_root / "datasets" / "owner" / "wangp-source"
        source_dataset.mkdir(parents=True)
        with zipfile.ZipFile(source_dataset / "wangp-source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("wgp.py", "# source marker")
            archive.writestr("shared/api.py", "# API marker")

        source_root = _find_wangp_root(
            self.bundle,
            input_root=input_root,
            extraction_root=self.root / "extracted",
        )

        self.assertEqual(source_root, self.root / "extracted" / "source-0")
        self.assertTrue((source_root / "wgp.py").is_file())
        self.assertTrue((source_root / "shared" / "api.py").is_file())

    def test_worker_rejects_unsafe_source_archive_paths(self):
        input_root = self.root / "kaggle-input"
        source_dataset = input_root / "datasets" / "owner" / "wangp-source"
        source_dataset.mkdir(parents=True)
        with zipfile.ZipFile(source_dataset / "wangp-source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("../outside.py", "# unsafe")

        with self.assertRaisesRegex(WorkerError, "unsafe path"):
            _find_wangp_root(
                self.bundle,
                input_root=input_root,
                extraction_root=self.root / "extracted",
            )

    def test_worker_resolves_versioned_model_mounts_and_configures_checkpoint_search(self):
        model_reference = "owner/wangp-fun-inp"
        self.config["model_datasets"] = [{"source": model_reference, "version": 1}]
        self._write_manifest([shot("shot-019", "reference.png")])
        input_root = self.root / "kaggle-input"
        model_root = input_root / "datasets" / "owner" / "wangp-fun-inp"
        model_root.mkdir(parents=True)
        (model_root / "model.safetensors").write_bytes(b"weights")
        configured = []

        with patch.object(
            worker_module,
            "_configure_checkpoint_paths",
            side_effect=lambda source_root, model_roots: configured.append((source_root, model_roots)),
        ):
            result = run_manifest(
                self.bundle / "wangp-kaggle-manifest.json",
                output_dir=self.output,
                source_root=self.root / "source",
                session_factory=FakeSession,
                input_root=input_root,
            )

        self.assertEqual(result["shots"][0]["status"], "done")
        self.assertEqual(configured, [(self.root / "source", [model_root.resolve()])])

    def test_worker_resolves_model_dataset_at_direct_kaggle_input_mount(self):
        input_root = self.root / "kaggle-input"
        model_root = input_root / "wangp-fun-inp"
        model_root.mkdir(parents=True)

        roots = _resolve_model_dataset_roots(
            [{"source": "owner/wangp-fun-inp", "version": 1}],
            input_root=input_root,
        )

        self.assertEqual(roots, [model_root.resolve()])

    def test_worker_reports_missing_model_mount_as_a_structured_startup_error(self):
        self.config["model_datasets"] = [{"source": "owner/wangp-model", "version": 1}]
        self._write_manifest([shot("shot-020", "reference.png")])
        result = run_manifest(
            self.bundle / "wangp-kaggle-manifest.json",
            output_dir=self.output,
            source_root=self.root / "source",
            session_factory=FakeSession,
            input_root=self.root / "empty-kaggle-input",
        )
        self.assertEqual(result["shots"][0]["status"], "error")
        self.assertIn("not mounted", result["shots"][0]["error"])

    def test_worker_installs_runtime_dependencies_only_when_configured(self):
        self.config["install_runtime_dependencies"] = True
        self._write_manifest([shot("shot-021", "reference.png")])

        with patch.object(worker_module, "_install_runtime_dependencies") as install:
            result = run_manifest(
                self.bundle / "wangp-kaggle-manifest.json",
                output_dir=self.output,
                source_root=self.root / "source",
                session_factory=FakeSession,
            )

        self.assertEqual(result["shots"][0]["status"], "done")
        install.assert_called_once_with()

    def test_worker_reports_api_failures_per_shot_without_losing_other_outputs(self):
        self._write_manifest([shot("shot-003", "reference.png"), shot("shot-004", "reference.png")])
        sessions = []

        def factory(**kwargs):
            session = FakeSession(fail_on="Scene shot-003", **kwargs)
            sessions.append(session)
            return session

        result = run_manifest(self.bundle / "wangp-kaggle-manifest.json", output_dir=self.output,
                              source_root=self.root / "source", session_factory=factory)
        self.assertEqual([item["status"] for item in result["shots"]], ["error", "done"])
        self.assertIn("model unavailable", result["shots"][0]["error"])
        self.assertEqual(len(sessions[0].calls), 2)

    def test_worker_rejects_tampered_identity_and_unallowlisted_or_nonvideo_models(self):
        manifest = self._write_manifest([shot("shot-005", "reference.png")])
        manifest["shots"][0]["settings"]["prompt"] = "tampered"
        with self.assertRaisesRegex(WorkerError, "SHA-256"):
            validate_manifest(manifest, self.config)

        self.config["supported_model_types"] = ["another-model"]
        valid = self._write_manifest([shot("shot-006", "reference.png")])
        with self.assertRaisesRegex(WorkerError, "not allowlisted"):
            validate_manifest(valid, self.config)

        self.config["supported_model_types"] = [MODEL_TYPE]
        sessions = []

        def factory(**kwargs):
            session = FakeSession(video_output=False, **kwargs)
            sessions.append(session)
            return session

        self._write_manifest([shot("shot-007", "reference.png")])
        result = run_manifest(self.bundle / "wangp-kaggle-manifest.json", output_dir=self.output,
                              source_root=self.root / "source", session_factory=factory)
        self.assertEqual(result["shots"][0]["status"], "error")
        self.assertIn("not declared as a video-output", result["shots"][0]["error"])
        self.assertFalse(sessions[0].calls)

    def test_worker_rejects_missing_or_escaping_staged_asset(self):
        self._write_manifest([shot("shot-008", "../outside.png")])
        result = run_manifest(self.bundle / "wangp-kaggle-manifest.json", output_dir=self.output,
                              source_root=self.root / "source", session_factory=FakeSession)
        self.assertEqual(result["shots"][0]["status"], "error")
        self.assertIn("missing or escapes", result["shots"][0]["error"])
        self.assertEqual(result["shots"][0]["shot_id"], "shot-008")

    def test_worker_rejects_tampered_config_and_unsafe_asset_archive_paths(self):
        manifest = self._write_manifest([shot("shot-009", "reference.png")])
        changed_config = {**self.config, "supported_model_types": ["another-model"]}
        with self.assertRaisesRegex(WorkerError, "worker-config.json SHA-256"):
            validate_manifest(manifest, changed_config)

        with zipfile.ZipFile(self.bundle / "wangp-assets.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("../escaped.png", b"not safe")
        with self.assertRaisesRegex(WorkerError, "unsafe path"):
            _extract_assets(self.bundle, self.root / "extract")

    def test_source_is_copied_to_writable_runtime_without_weights_or_local_config(self):
        source = self.root / "source"
        (source / "wgp_config.json").write_text("{}", encoding="utf-8")
        (source / "model.safetensors").write_bytes(b"weights")
        (source / "shared" / "api.py").write_text("api", encoding="utf-8")
        destination = self.root / "writable-source"
        _copy_wangp_source(source, destination)
        self.assertTrue((destination / "wgp.py").is_file())
        self.assertTrue((destination / "shared" / "api.py").is_file())
        self.assertFalse((destination / "wgp_config.json").exists())
        self.assertFalse((destination / "model.safetensors").exists())


if __name__ == "__main__":
    unittest.main()
